#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "qwen4-tail.cuh"
#include "ssm-conv.cuh"
#include "top-k-mask.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include "../ggml-icepick.h"

#include <cuda/atomic>

#include <atomic>
#include <cfloat>
#include <cinttypes>
#include <mutex>
#include <unordered_map>
#include <vector>

// A job on this GPU costs 0.5 to 1 us even if it does nothing, because each one waits until the job in front has ended. The
// jobs here do the work of several small ones side by side. A block takes one part of the work, chosen by its index.

static constexpr int QWEN4_TAIL_MAX_ROWS = 5; // tokens

// row-groups, see ggml_cuda_row_groups: a block computes the tokens t0 to t0 + nt - 1, the places behind them repeat the last one and are not written
static constexpr int QWEN4_GROUP = GGML_CUDA_GROUP_ROWS;

static int qwen4_n_groups(const int64_t n_tokens) {
    return ggml_cuda_row_groups(n_tokens) ? (int) ((n_tokens + QWEN4_GROUP - 1)/QWEN4_GROUP) : 1;
}

static bool qwen4_tail_rows_ok(const int64_t n_tokens, const int64_t n_max = QWEN4_TAIL_MAX_ROWS) {
    return n_tokens <= n_max || ggml_cuda_row_groups(n_tokens);
}

// ---- the start of a recurrent layer

// values of one row of a table: row row[0] of src
struct qwen4_row_copy {
    const float *   src;
    const int32_t * row;
    float *         dst;
    int64_t         stride;
    int64_t         n;
};

struct qwen4_memory_in_args {
    // the short convolution, see ssm_conv_state_f32
    ggml_cuda_ssm_conv_state conv;
    const float *            conv_w;
    float *                  conv_dst;
    int64_t                  conv_stride_dst;
    // the matmul of beta and alpha
    const char *             ba;
    const block_q8_1 *       ba_y;
    float *                  ba_dst;
    int64_t                  ba_stride_dst;
    // the pending rows that the gated delta net replays, it overwrites them in the same job and so reads a copy
    qwen4_row_copy           copies[3];
    // blocks of each part
    int                      n_conv;
    int                      n_ba;
    int                      n_tokens;
};

static constexpr int     QWEN4_THREADS     = 128;
static constexpr int     QWEN4_COPY_ITERS  = 8;
static constexpr int64_t QWEN4_COPY_VALUES = QWEN4_THREADS*QWEN4_COPY_ITERS*4; // per block
static constexpr int     QWEN4_BA_COLS     = 2048;
static constexpr int     QWEN4_BA_ROWS     = 2; // per block
static constexpr int     QWEN4_BA_MAX_ROWS = 4; // tokens, more go through another matmul with another order of the sums

// the arithmetic of ssm_conv_state_f32 for one block of channels, but all values are requested at once
template <int n_tokens>
static __device__ __forceinline__ void qwen4_conv_block(const qwen4_memory_in_args & a, const int tid) {
    constexpr int d_conv = 4;
    const ggml_cuda_ssm_conv_state & s = a.conv;

    const int64_t c = (int64_t) blockIdx.x*QWEN4_THREADS + tid;

    // only weights, which no job writes, are read before the wait
    const float4 w4 = ((const float4 *) a.conv_w)[c];
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float x[d_conv - 1 + n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        x[d_conv - 1 + t] = s.x[t*s.x_st + c];
    }
    const int32_t c0 = s.cols[0];
    const int32_t c1 = s.cols[1];
    const int32_t c2 = s.cols[2];
    x[0] = s.state[c*s.state_sc + c0*s.state_sj];
    x[1] = s.state[c*s.state_sc + c1*s.state_sj];
    x[2] = s.state[c*s.state_sc + c2*s.state_sj];

    const float w[d_conv] = { w4.x, w4.y, w4.z, w4.w };
    const float b = 0.0f;
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        float sumf = 0.0f;
#pragma unroll
        for (int j = 0; j < d_conv; ++j) {
            sumf += x[t + j] * w[j];
        }
        sumf += b;
        a.conv_dst[t*a.conv_stride_dst + c] = ggml_cuda_op_silu_single(sumf);
    }

    // the store can be the history itself, this thread has read all that it needs of its channel
    const int first = d_conv - 1 + n_tokens - (int) s.n_dst;
#pragma unroll
    for (int k = 0; k < d_conv - 1 + n_tokens; ++k) {
        if (k >= first) {
            s.store[c*s.store_sc + (k - first)*s.store_sj] = x[k];
        }
    }
}

// two rows of mul_mat_vec_q for Q8_0 rows of 2048 values and up to 4 tokens: same threads and same order of the sums
template <int n_tokens, bool groups>
static __device__ __forceinline__ void qwen4_beta_alpha_block(const qwen4_memory_in_args & a, const int block_group, const int tid) {
    const int block = groups ? block_group % (a.n_ba/((a.n_tokens + n_tokens - 1)/n_tokens)) : block_group;
    const int t0    = groups ? block_group / (a.n_ba/((a.n_tokens + n_tokens - 1)/n_tokens))*n_tokens : 0;
    const int nt    = groups ? min(n_tokens, a.n_tokens - t0) : n_tokens;
    constexpr int n_warps = QWEN4_THREADS/WARP_SIZE;
    constexpr int n_iters = QWEN4_BA_COLS/(8*QWEN4_THREADS); // a thread has 8 values of one q8_0 block in each

    const int row0 = QWEN4_BA_ROWS*block;
    const int kqs  = 2*(tid % 4);

    mmvq_q8_row w[n_iters][QWEN4_BA_ROWS];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int i = 0; i < QWEN4_BA_ROWS; ++i) {
            mmvq_q8_load_row(w[k][i], a.ba, (row0 + i)*(QWEN4_BA_COLS/32) + k*8*n_warps + tid/4, kqs);
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    mmvq_q8_col c[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            mmvq_q8_load_col(c[k][j], a.ba_y + (t0 + (groups ? min(j, nt - 1) : j))*(QWEN4_BA_COLS/32) + k*8*n_warps + tid/4, kqs);
        }
    }

    float tmp[n_tokens][QWEN4_BA_ROWS] = {{0.0f}};
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
            for (int i = 0; i < QWEN4_BA_ROWS; ++i) {
                tmp[j][i] += mmvq_q8_dot(w[k][i], c[k][j]);
            }
        }
    }

    __shared__ float s_tmp[n_warps - 1][n_tokens][QWEN4_BA_ROWS][WARP_SIZE];
    const int warp = tid/WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
            for (int i = 0; i < QWEN4_BA_ROWS; ++i) {
                s_tmp[warp - 1][j][i][lane] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }

#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
        for (int i = 0; i < QWEN4_BA_ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < n_warps - 1; ++l) {
                tmp[j][i] += s_tmp[l][j][i][lane];
            }
            tmp[j][i] = warp_reduce_sum(tmp[j][i]);
            if (lane == i && (!groups || j < nt)) {
                a.ba_dst[(t0 + j)*a.ba_stride_dst + row0 + i] = tmp[j][i];
            }
        }
    }
}

static __device__ __forceinline__ void qwen4_copy_block(const qwen4_memory_in_args & a, int block, const int tid) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    int s = 0;
    for (; s < 2; ++s) {
        const int n_blocks = (int) ((a.copies[s].n + QWEN4_COPY_VALUES - 1)/QWEN4_COPY_VALUES);
        if (block < n_blocks) {
            break;
        }
        block -= n_blocks;
    }
    const float4 * src = (const float4 *) (a.copies[s].src + a.copies[s].row[0]*a.copies[s].stride);
    float4 *       dst = (float4 *) a.copies[s].dst;
    const int64_t  n4  = a.copies[s].n/4;

    const int64_t i0 = (int64_t) block*(QWEN4_COPY_VALUES/4) + tid;
    float4 v[QWEN4_COPY_ITERS];
#pragma unroll
    for (int k = 0; k < QWEN4_COPY_ITERS; ++k) {
        if (i0 + k*QWEN4_THREADS < n4) {
            v[k] = src[i0 + k*QWEN4_THREADS];
        }
    }
#pragma unroll
    for (int k = 0; k < QWEN4_COPY_ITERS; ++k) {
        if (i0 + k*QWEN4_THREADS < n4) {
            dst[i0 + k*QWEN4_THREADS] = v[k];
        }
    }
}

// What a recurrent layer needs before its gated delta net, in one job: the copies of the pending rows, the convolution of
// q, k and v with its history, and for up to 4 tokens the matmul of beta and alpha. None of them reads what another one writes.
template <int n_tokens, bool groups = false>
__launch_bounds__(QWEN4_THREADS, 1)
static __global__ void qwen4_memory_in(const qwen4_memory_in_args a) {
    const int tid = threadIdx.x;
    if ((int) blockIdx.x < a.n_conv) {
        qwen4_conv_block<n_tokens>(a, tid);
        return;
    }
    if constexpr (n_tokens <= QWEN4_BA_MAX_ROWS || groups) {
        if ((int) blockIdx.x < a.n_conv + a.n_ba) {
            qwen4_beta_alpha_block<groups ? QWEN4_GROUP : n_tokens, groups>(a, blockIdx.x - a.n_conv, tid);
            return;
        }
    }
    qwen4_copy_block(a, blockIdx.x - a.n_conv - a.n_ba, tid);
}

// ---- the end of the expert block

static constexpr int QWEN4_FFN_MAX_ROWS = 4;    // tokens, more go through other matmuls with another order of the sums
static constexpr int QWEN4_N_EMBD       = 2048;
static constexpr int QWEN4_N_FF         = 512;  // of the shared expert
static constexpr int QWEN4_N_USED       = 8;    // experts of a token

struct qwen4_shared_in_args {
    const char *       gate; // [2048, 512] Q8_0
    const char *       up;
    const block_q8_1 * y;    // the input as q8_1 rows and as F32
    const float *      x;
    const float *      w;    // [2048], the weights of the share
    float *            glu;
    float *            share;
    int64_t            s_x;
    int64_t            s_share;
    int                n_tokens;
};

// two rows of the gate and the up matmul and their product, see qwen4_beta_alpha_block
template <int n_tokens, bool groups>
static __device__ __forceinline__ void qwen4_shared_glu_block(const qwen4_shared_in_args & a, const int tid) {
    constexpr int n_warps = QWEN4_THREADS/WARP_SIZE;
    constexpr int n_iters = QWEN4_N_EMBD/(8*QWEN4_THREADS);
    constexpr int n_rows  = 2;

    const int row0 = n_rows*blockIdx.x;
    const int t0 = groups ? blockIdx.y*n_tokens : 0;
    const int nt = groups ? min(n_tokens, a.n_tokens - t0) : n_tokens;
    const int kqs  = 2*(tid % 4);

    mmvq_q8_row w[2][n_iters][n_rows];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
#pragma unroll
            for (int i = 0; i < n_rows; ++i) {
                mmvq_q8_load_row(w[m][k][i], m == 0 ? a.gate : a.up, (row0 + i)*(QWEN4_N_EMBD/32) + k*8*n_warps + tid/4, kqs);
            }
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    mmvq_q8_col c[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            mmvq_q8_load_col(c[k][j], a.y + (t0 + (groups ? min(j, nt - 1) : j))*(QWEN4_N_EMBD/32) + k*8*n_warps + tid/4, kqs);
        }
    }

    float tmp[2][n_tokens][n_rows] = {{{0.0f}}};
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
                for (int i = 0; i < n_rows; ++i) {
                    tmp[m][j][i] += mmvq_q8_dot(w[m][k][i], c[k][j]);
                }
            }
        }
    }

    __shared__ float s_tmp[n_warps - 1][2][n_tokens][n_rows][WARP_SIZE];
    const int warp = tid/WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (warp > 0) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
                for (int i = 0; i < n_rows; ++i) {
                    s_tmp[warp - 1][m][j][i][lane] = tmp[m][j][i];
                }
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }

#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int l = 0; l < n_warps - 1; ++l) {
                    tmp[m][j][i] += s_tmp[l][m][j][i][lane];
                }
                tmp[m][j][i] = warp_reduce_sum(tmp[m][j][i]);
            }
            if (lane == i && (!groups || j < nt)) {
                a.glu[(t0 + j)*QWEN4_N_FF + row0 + i] = __fmul_rn(ggml_cuda_op_silu_single(tmp[0][j][i]), tmp[1][j][i]);
            }
        }
    }
}

// one row of mul_mat_vec_f for F32 rows of 2048 values. It has 256 threads, a thread here does the work of two of them.
template <int n_tokens, bool groups>
static __device__ __forceinline__ void qwen4_share_block(const qwen4_shared_in_args & a, const int tid) {
    constexpr int n_iters = 4;
    constexpr int threads = 2*QWEN4_THREADS;
    const int t0 = groups ? blockIdx.y*n_tokens : 0;
    const int nt = groups ? min(n_tokens, a.n_tokens - t0) : n_tokens;

    float2 w[2][n_iters];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
            w[h][k] = ((const float2 *) a.w)[tid + h*QWEN4_THREADS + k*threads];
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float2 x[2][n_iters][n_tokens];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
                x[h][k][j] = ((const float2 *) (a.x + (t0 + (groups ? min(j, nt - 1) : j))*a.s_x))[tid + h*QWEN4_THREADS + k*threads];
            }
        }
    }

    __shared__ float s_sum[n_tokens][threads/WARP_SIZE];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < n_iters; ++k) {
                ggml_cuda_mad(sum, w[h][k].x, x[h][k][j].x);
                ggml_cuda_mad(sum, w[h][k].y, x[h][k][j].y);
            }
            sum = warp_reduce_sum(sum);
            if (tid % WARP_SIZE == 0) {
                s_sum[j][tid/WARP_SIZE + h*(QWEN4_THREADS/WARP_SIZE)] = sum;
            }
        }
    }
    __syncthreads();
    if (tid >= WARP_SIZE) {
        return;
    }
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
        float sum = tid < threads/WARP_SIZE ? s_sum[j][tid] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (tid == 0 && (!groups || j < nt)) {
            a.share[(t0 + j)*a.s_share] = sum;
        }
    }
}

// The first two matmuls of the shared expert with their product, and the matmul that gives its share for each token.
template <int n_tokens, bool groups = false>
__launch_bounds__(QWEN4_THREADS, 1)
static __global__ void qwen4_shared_in(const qwen4_shared_in_args a) {
    if (blockIdx.x < QWEN4_N_FF/2) {
        qwen4_shared_glu_block<n_tokens, groups>(a, threadIdx.x);
    } else {
        qwen4_share_block<n_tokens, groups>(a, threadIdx.x);
    }
}

// The products of 256 consecutive values of a Q8_0 row and their q8_1 counterpart for the 32 threads that share them in
// mul_mat_vec_q, thread i has the values 8*i to 8*i + 7. s: 8 blocks of 34 bytes, the values of the even ones start in the middle of an int.
static __device__ __forceinline__ void qwen4_q8_products(float (&p)[32], const int4 * s, const int4 * q, const float * dq) {
    constexpr int n16 = 17;
    int w[4*n16];
#pragma unroll
    for (int k = 0; k < n16; ++k) {
        const int4 t = s[k];
        w[4*k + 0] = t.x;
        w[4*k + 1] = t.y;
        w[4*k + 2] = t.z;
        w[4*k + 3] = t.w;
    }
    int u[64];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int4 t = q[k];
        u[4*k + 0] = t.x;
        u[4*k + 1] = t.y;
        u[4*k + 2] = t.z;
        u[4*k + 3] = t.w;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int *  wb = w + 17*(b/2);
        const float  d  = __half2float(__ushort_as_half((unsigned short) (b % 2 == 0 ? wb[0] & 0xffff : (int) ((unsigned) wb[8] >> 16))));
        const float  dd = d*dq[b];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int v[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                v[h] = b % 2 == 0 ? (int) __funnelshift_r((unsigned) wb[2*i + h], (unsigned) wb[2*i + h + 1], 16) : wb[9 + 2*i + h];
            }
            const int sumi = ggml_cuda_dp4a(v[1], u[8*b + 2*i + 1], ggml_cuda_dp4a(v[0], u[8*b + 2*i], 0));
            p[4*b + i] = __fmul_rn(dd, (float) sumi);
        }
    }
}

struct qwen4_ffn_tail_args {
    const char *  down;    // [512, 2048] Q8_0
    const float * glu;     // [512, n_tokens]
    const float * share;
    const float * experts; // [2048, 8, n_tokens]
    const float * weights; // [8, n_tokens]
    float *       dst;
    int64_t       s_share;
    int64_t       s_dst;
    float         zero;
    int           n_tokens;
};

// The end of the expert block:
//     shared = down*glu                                               as mul_mat_vec_q with q8_1 values
//     dst    = sum over the experts of expert*weight + shared*sigmoid(share)
// A block has 32 rows of the matrix, warp t computes token t and thread i row i. The matrix is loaded before the job in front has ended.
template <bool groups>
__launch_bounds__(QWEN4_FFN_MAX_ROWS*WARP_SIZE, 1)
static __global__ void qwen4_ffn_tail(const qwen4_ffn_tail_args a) {
    constexpr int n16 = 2*17; // of a row of 16 q8_0 blocks

    const int lane = threadIdx.x;
    const int it   = threadIdx.y;
    const int nt   = blockDim.y;
    const int row  = blockIdx.x*WARP_SIZE + lane;
    const int tok  = groups ? min((int) blockIdx.y*nt + it, a.n_tokens - 1) : it; // of all tokens

    __shared__ int4  s_w[WARP_SIZE*n16];
    __shared__ int4  s_q[QWEN4_FFN_MAX_ROWS][QWEN4_N_FF/16];
    __shared__ float s_d[QWEN4_FFN_MAX_ROWS][QWEN4_N_FF/32];

    // the warps share the loads of the rows
    {
        const int4 * src = (const int4 *) a.down + (int64_t) blockIdx.x*WARP_SIZE*n16;
        for (int k = it; k < n16; k += nt) {
            s_w[k*WARP_SIZE + lane] = src[k*WARP_SIZE + lane];
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float4 x[4];
    float  e[QWEN4_N_USED];
    float  w[QWEN4_N_USED];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        x[k] = ((const float4 *) (a.glu + tok*QWEN4_N_FF))[k*WARP_SIZE + lane];
    }
#pragma unroll
    for (int k = 0; k < QWEN4_N_USED; ++k) {
        e[k] = a.experts[(int64_t) (tok*QWEN4_N_USED + k)*QWEN4_N_EMBD + row];
        w[k] = a.weights[tok*QWEN4_N_USED + k];
    }
    const float share = a.share[tok*a.s_share];

    // the arithmetic of ggml_cuda_store_q8_1, a block of 32 values is on 8 lanes. The matmul only needs d.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = x[k];
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);

        const float d = amax / 127.0f;
        char4 q;
        q.x = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
        q.y = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
        q.z = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
        q.w = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);
        ((char4 *) s_q[it])[k*WARP_SIZE + lane] = q;
        if (lane % 8 == 0) {
            s_d[it][k*4 + lane/8] = __half2float(__float2half_rn(d));
        }
    }
    __syncthreads();

    // mul_mat_vec_q has the first 256 values on one warp and the others on the next one, adds both, and then the 32 lanes
    float p[2][32];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        qwen4_q8_products(p[h], s_w + lane*n16 + h*(n16/2), s_q[it] + h*16, s_d[it] + h*8);
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        p[0][i] = __fadd_rn(p[0][i], p[1][i]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < offset; ++i) {
            p[0][i] = __fadd_rn(p[0][i], p[0][i + offset]);
        }
    }
    // the idle warps of the matmul add zeros, which turn a sum of -0 into +0. Not a constant, the compiler would drop it.
    const float shared = __fadd_rn(p[0][0], a.zero);

    float sum = __fmul_rn(e[0], w[0]);
#pragma unroll
    for (int k = 1; k < QWEN4_N_USED; ++k) {
        sum = fmaf(e[k], w[k], sum);
    }

    if (groups && (int) blockIdx.y*nt + it != tok) {
        return; // no token
    }
    a.dst[tok*a.s_dst + row] = __fadd_rn(sum, __fmul_rn(shared, 1.0f / (1.0f + expf(-share))));
}

// ---- the router

static constexpr int QWEN4_N_EXPERT       = 256;
static constexpr int QWEN4_ROUTER_THREADS = 256;

// an expert and its probability in one number: a larger one is the better expert, of two equal ones the one with the lower id
static __device__ __forceinline__ int64_t qwen4_expert_key(const float p, const int id) {
    return (int64_t) (((uint64_t) (uint32_t) __float_as_int(p) << 32) | (uint32_t) (QWEN4_N_EXPERT - 1 - id));
}

static __device__ __forceinline__ void qwen4_sort_pair(int64_t & a, int64_t & b) {
    const int64_t hi = a > b ? a : b;
    const int64_t lo = a > b ? b : a;
    a = hi;
    b = lo;
}

// The 8 best experts of the 256 that a warp holds, in falling order, on all lanes.
static __device__ __forceinline__ void qwen4_top8(int64_t (&k)[QWEN4_N_USED]) {
    // each lane sorts its 8 keys: odd-even merge sort
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        qwen4_sort_pair(k[i], k[i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        qwen4_sort_pair(k[i], k[i + 2]);
        qwen4_sort_pair(k[i + 1], k[i + 3]);
        qwen4_sort_pair(k[i + 1], k[i + 2]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qwen4_sort_pair(k[i], k[i + 4]);
    }
    qwen4_sort_pair(k[2], k[4]);
    qwen4_sort_pair(k[3], k[5]);
#pragma unroll
    for (int i = 1; i < 7; i += 2) {
        qwen4_sort_pair(k[i], k[i + 1]);
    }

    // two sorted lists: the better one of a[i] and b[7 - i] for each i are the 8 best of both, in an order that three rounds sort
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        int64_t o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] = ggml_cuda_shfl_xor(k[i], offset);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            k[i] = k[i] > o[7 - i] ? k[i] : o[7 - i];
        }
#pragma unroll
        for (int d = 4; d > 0; d /= 2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & d) == 0) {
                    qwen4_sort_pair(k[i], k[i + d]);
                }
            }
        }
    }
}

struct qwen4_router_args {
    const float * w;       // [2048, 256]
    const float * x;       // [2048, n_tokens]
    float *       logits;  // [256, n_tokens]
    float *       weights; // [8, n_tokens]
    int32_t *     ids;     // [256, n_tokens], the first 8 of each row are used
    int *         n_done;  // 0 between the jobs
    int64_t       s_x;
    float         clamp;
    bool          early;
};

// The scores of all experts, and the 8 best of each token with their weights. A block computes one expert like mul_mat_vec_f.
// The last block that ends picks the experts, like topk_moe_cuda: one warp for each token.
template <int n_tokens>
__launch_bounds__(QWEN4_ROUTER_THREADS, 1)
static __global__ void qwen4_router(const qwen4_router_args a) {
    constexpr int n_iters = QWEN4_N_EMBD/(2*QWEN4_ROUTER_THREADS);
    constexpr int n_warps = QWEN4_ROUTER_THREADS/WARP_SIZE;

    const int tid  = threadIdx.x;
    const int warp = tid/WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    __shared__ float s_sum[n_tokens][n_warps];
    __shared__ int   s_last;

    if (!a.early) {
        ggml_cuda_pdl_sync();
    }
    float2 w[n_iters];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
        w[k] = ((const float2 *) (a.w + blockIdx.x*QWEN4_N_EMBD))[tid + k*QWEN4_ROUTER_THREADS];
    }
    ggml_cuda_pdl_lc();
    if (a.early) {
        ggml_cuda_pdl_sync();
    }

    float2 x[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            x[k][j] = ((const float2 *) (a.x + j*a.s_x))[tid + k*QWEN4_ROUTER_THREADS];
        }
    }
    float sum[n_tokens];
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
        sum[j] = 0.0f;
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
            ggml_cuda_mad(sum[j], w[k].x, x[k][j].x);
            ggml_cuda_mad(sum[j], w[k].y, x[k][j].y);
        }
    }
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
        sum[j] = warp_reduce_sum(sum[j]);
        if (lane == 0) {
            s_sum[j][warp] = sum[j];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            sum[j] = lane < n_warps ? s_sum[j][lane] : 0.0f;
            sum[j] = warp_reduce_sum(sum[j]);
        }
        if (lane == 0) {
            // one thread writes the scores of this block and counts it, so the block that counts last sees the scores of all blocks
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
                a.logits[j*QWEN4_N_EXPERT + blockIdx.x] = sum[j];
            }
            cuda::atomic_ref<int, cuda::thread_scope_device> n_done(*a.n_done);
            const bool last = n_done.fetch_add(1, cuda::memory_order_acq_rel) == QWEN4_N_EXPERT - 1;
            if (last) {
                *a.n_done = 0; // for the next job, no other block uses it any more
            }
            s_last = last;
        }
    }
    __syncthreads();
    if (!s_last || warp >= n_tokens) {
        return;
    }

    float p[QWEN4_N_USED]; // of the experts lane + 32*i
#pragma unroll
    for (int i = 0; i < QWEN4_N_USED; ++i) {
        p[i] = a.logits[warp*QWEN4_N_EXPERT + i*WARP_SIZE + lane];
    }
    // the results can have the memory of the scores
    __syncthreads();

    // softmax_warp_inplace
    float max_val = -INFINITY;
#pragma unroll
    for (int i = 0; i < QWEN4_N_USED; ++i) {
        max_val = max(max_val, p[i]);
    }
    max_val = warp_reduce_max(max_val);
    float p_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < QWEN4_N_USED; ++i) {
        const float val = expf(p[i] - max_val);
        p[i]   = val;
        p_sum += val;
    }
    p_sum = warp_reduce_sum(p_sum);
    const float inv_p_sum = 1.0f / p_sum;

    int64_t key[QWEN4_N_USED];
#pragma unroll
    for (int i = 0; i < QWEN4_N_USED; ++i) {
        p[i] *= inv_p_sum;
        if (__isnanf(p[i])) {
            p[i] = -FLT_MAX;
        }
        key[i] = qwen4_expert_key(p[i], lane + i*WARP_SIZE);
    }
    qwen4_top8(key);

    // the weights of the picked experts sum up to 1. The sum has the order of topk_moe_cuda: first on the lane that had the expert
    float best[QWEN4_N_USED];
    float sum_w = 0.0f;
#pragma unroll
    for (int k = 0; k < QWEN4_N_USED; ++k) {
        const int id = QWEN4_N_EXPERT - 1 - (int) (uint32_t) key[k];
        best[k] = __int_as_float((int) (key[k] >> 32));
        if (id % WARP_SIZE == lane) {
            sum_w += best[k];
        }
    }
    sum_w = warp_reduce_sum(sum_w);
    sum_w = max(sum_w, a.clamp);
    const float inv_sum_w = 1.0f / sum_w;

#pragma unroll
    for (int k = 0; k < QWEN4_N_USED; ++k) {
        if (k == lane) {
            a.ids[warp*QWEN4_N_EXPERT + k]   = QWEN4_N_EXPERT - 1 - (int) (uint32_t) key[k];
            a.weights[warp*QWEN4_N_USED + k] = best[k] * inv_sum_w;
        }
    }
}

// ---- the selection of old blocks for the look back

static constexpr int QWEN4_INDEX_THREADS = 256;
static constexpr int QWEN4_INDEX_KEYS    = 64;  // blocks that a CUDA block scores
static constexpr int QWEN4_INDEX_HEADS   = 4;
static constexpr int QWEN4_INDEX_CELLS   = 4;   // of a block
static constexpr int QWEN4_INDEX_TOP     = 512; // blocks that a token can look back at, Qwen4 takes 2048 cells
static constexpr int QWEN4_INDEX_PAIRS   = QWEN4_INDEX_THREADS/2;
static constexpr int QWEN4_INDEX_NETWORK = 1024; // not more than 8*QWEN4_INDEX_THREADS

struct qwen4_index_args {
    const half *    keys;      // [128, cells], the pooled keys in the cache
    const int32_t * pool_cell; // [n_pool], the cell of the key of a block
    const float *   q;         // [128, 4, n_tokens]
    const half *    pool_mask; // [n_pool, n_tokens]
    const int32_t * blocks;    // [4, n_pool], the cells of a block
    const int32_t * extra;     // [n_extra, n_tokens], more cells
    float *         score;     // [n_pool, n_tokens]
    int32_t *       rows;      // [n_res, n_tokens], the cells to look back at, -1 for none
    half *          sel;       // the mask of these lists
    int *           n_done;    // [n_tokens], 0 between the jobs
    int64_t         s_keys;
    int64_t         s_q1;
    int64_t         s_q2;
    int64_t         s_pool_mask;
    int64_t         s_blocks;
    int64_t         s_extra;
    int64_t         s_score;
    int64_t         s_rows;
    int64_t         s_sel;
    int             n_pool;
    int             n_top;
    int             n_res;
    int             n_extra;
    int             n_kv;
    float           weight;
    bool            network;   // of equal scores at the limit take those that the bitonic argsort takes, else the first ones
};

// a larger key is a better block, 0 for a block that the token does not see. The scores are sums of values >= 0.
static __device__ __forceinline__ uint32_t qwen4_block_key(const float score) {
    return score > -INFINITY ? (uint32_t) __float_as_int(score) + 1 : 0;
}

// the order of the compare and swap steps of k_argsort_f32_i32 in falling order, see bitonic_step
static __device__ __forceinline__ void qwen4_argsort_network(const float * score, int * idx, const int n, const int tid) {
    int n_pad = 1;
    while (n_pad < n) {
        n_pad *= 2;
    }
    for (int i = tid; i < n_pad; i += QWEN4_INDEX_THREADS) {
        idx[i] = i;
    }
    __syncthreads();
    for (int k = 2; k <= n_pad; k *= 2) {
        for (int j = k/2; j > 0; j /= 2) {
            for (int i = tid; i < n_pad; i += QWEN4_INDEX_THREADS) {
                const int o = i ^ j;
                if (o <= i) {
                    continue;
                }
                const int  a    = idx[i];
                const int  b    = idx[o];
                const bool swap = (i & k) == 0 ? a >= n || (b < n && score[a] < score[b]) : b >= n || (a < n && score[a] > score[b]);
                if (swap) {
                    idx[i] = b;
                    idx[o] = a;
                }
            }
            __syncthreads();
        }
    }
}

// f(i, score[i]) for i = first, first + step, ... below end. Asks for n_ahead values at once: one after the other each of them would cost a wait
template <int n_ahead, typename F>
static __device__ __forceinline__ void qwen4_each_score(const float * score, const int first, const int end, const int step, F && f) {
    for (int i0 = first; i0 < end; i0 += n_ahead*step) {
        float v[n_ahead];
#pragma unroll
        for (int l = 0; l < n_ahead; ++l) {
            v[l] = score[i0 + l*step < end ? i0 + l*step : i0];
        }
#pragma unroll
        for (int l = 0; l < n_ahead; ++l) {
            if (i0 + l*step < end) {
                f(i0 + l*step, v[l]);
            }
        }
    }
}

// shared memory of qwen4_pick_blocks, one for all of its variants
struct qwen4_pick_shared {
    static constexpr int n_warps = QWEN4_INDEX_THREADS/WARP_SIZE;
    static constexpr int n_bins  = QWEN4_INDEX_THREADS;
    static constexpr int n_hists = 8; // the lanes of a warp use different ones, which saves conflicts

    int      hist[n_hists][n_bins];
    int      warp[n_warps][2];
    uint32_t lim[n_warps][2];
    int      found[3];
    uint32_t bits[QWEN4_INDEX_NETWORK/32];
};

// The n_top best blocks of a token in rising order of their index. All threads of a block call this.
template <int n_ahead>
static __device__ __forceinline__ void qwen4_pick_blocks(qwen4_pick_shared & s, const float * score, const int n_pool, const int n_top, const bool network, int * picks, const int tid) {
    constexpr int n_warps = qwen4_pick_shared::n_warps;
    constexpr int n_bins  = qwen4_pick_shared::n_bins;
    constexpr int n_hists = qwen4_pick_shared::n_hists;

    const int warp = tid/WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    if (n_top == n_pool) {
        for (int i = tid; i < n_top; i += QWEN4_INDEX_THREADS) {
            picks[i] = i;
        }
        __syncthreads();
        return;
    }

    auto & s_hist  = s.hist;
    auto & s_warp  = s.warp;
    auto & s_lim   = s.lim;
    auto & s_found = s.found;
    auto & s_bits  = s.bits;

    // The keys are in 128 groups of two lanes. At least 128 keys are not below the smallest of the 128 maxima.
    // For more: each of the 256 threads has two keys or more, so at least 512 keys are not below the smallest of the 256 second largest ones.
    const bool pairs = n_top <= QWEN4_INDEX_PAIRS;
    uint32_t hi = 0;
    uint32_t second = 0;
    qwen4_each_score<n_ahead>(score, tid, n_pool, QWEN4_INDEX_THREADS, [&](const int, const float v) {
        const uint32_t k = qwen4_block_key(v);
        second = k > hi ? hi : k > second ? k : second;
        hi     = hi > k ? hi : k;
    });
    uint32_t lo = pairs ? hi : second;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        const uint32_t h = ggml_cuda_shfl_xor(hi, offset);
        const uint32_t l = ggml_cuda_shfl_xor(lo, offset);
        hi = hi > h ? hi : h;
        lo = pairs && offset == WARP_SIZE/2 ? (lo > l ? lo : l) : (lo < l ? lo : l);
    }
    if (lane == 0) {
        s_lim[warp][0] = lo;
        s_lim[warp][1] = hi;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        lo = lo < s_lim[w][0] ? lo : s_lim[w][0];
        hi = hi > s_lim[w][1] ? hi : s_lim[w][1];
    }

    // narrow the range of keys [lo, hi] that holds the last one to take. All keys above are taken, n_left are still to take.
    int  n_left = n_top;
    bool all    = false; // take all that are left in the range
    while (lo < hi && !all) {
        const int shift = max(0, 24 - __clz(hi - lo)); // 256 parts of the range
#pragma unroll
        for (int h = 0; h < n_hists; ++h) {
            s_hist[h][tid] = 0;
        }
        __syncthreads();
        qwen4_each_score<n_ahead>(score, tid, n_pool, QWEN4_INDEX_THREADS, [&](const int, const float v) {
            const uint32_t k = qwen4_block_key(v);
            if (k >= lo && k <= hi) {
                atomicAdd(&s_hist[lane % n_hists][(k - lo) >> shift], 1);
            }
        });
        __syncthreads();

        // the number of keys in this part and above, thread 0 has the highest part
        const int part = n_bins - 1 - tid;
        int count = 0;
#pragma unroll
        for (int h = 0; h < n_hists; ++h) {
            count += s_hist[h][part];
        }
        int sum = count;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset *= 2) {
            const int o = ggml_cuda_shfl_up(sum, offset);
            sum += lane >= offset ? o : 0;
        }
        if (lane == WARP_SIZE - 1) {
            s_warp[warp][0] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            sum += w < warp ? s_warp[w][0] : 0;
        }
        if (sum >= n_left && sum - count < n_left) { // one thread
            s_found[0] = part;
            s_found[1] = count;
            s_found[2] = n_left - (sum - count);
        }
        __syncthreads();
        lo    += (uint32_t) s_found[0] << shift;
        n_left = s_found[2];
        all    = s_found[1] == n_left;
        const uint32_t end = lo + ((1u << shift) - 1);
        hi = hi < end ? hi : end;
        __syncthreads();
    }

    // equal scores at the limit
    const bool sorted = network && !all;
    if (sorted) {
        // every step of the network reads two scores, so they are next to the indices in shared memory
        static_assert(n_hists*n_bins >= 2*QWEN4_INDEX_NETWORK, "no room for the network");
        int   * idx  = &s_hist[0][0];
        float * near = (float *) (idx + QWEN4_INDEX_NETWORK);
        for (int i = tid; i < n_pool; i += QWEN4_INDEX_THREADS) {
            near[i] = score[i];
        }
        qwen4_argsort_network(near, idx, n_pool, tid);
        if (tid < QWEN4_INDEX_NETWORK/32) {
            s_bits[tid] = 0;
        }
        __syncthreads();
        for (int i = tid; i < n_top; i += QWEN4_INDEX_THREADS) {
            atomicOr(&s_bits[idx[i]/32], 1u << (idx[i] % 32));
        }
        __syncthreads();
    }

    // sure: is taken. tie: is taken if it is one of the first n_left of them
    const auto look = [&](const int i, const float v, bool & sure, bool & tie) {
        if (sorted) {
            sure = (s_bits[i/32] >> (i % 32)) & 1;
            tie  = false;
        } else {
            const uint32_t k = qwen4_block_key(v);
            sure = all ? k >= lo : k > lo;
            tie  = !all && k == lo;
        }
    };
    // each warp has a part of the blocks, n_pool is a multiple of 64
    const int n_tiles = (n_pool/WARP_SIZE + n_warps - 1)/n_warps;
    const int begin   = warp*n_tiles*WARP_SIZE;
    const int end     = min(begin + n_tiles*WARP_SIZE, n_pool);
    const uint32_t below = (1u << lane) - 1;

    int n_sure = 0;
    int n_tie  = 0;
    qwen4_each_score<n_ahead>(score, begin + lane, end, WARP_SIZE, [&](const int i, const float v) { // all lanes of a warp, end is a multiple of 32
        bool sure, tie;
        look(i, v, sure, tie);
        n_sure += __popc(ggml_cuda_ballot(sure));
        n_tie  += __popc(ggml_cuda_ballot(tie));
    });
    if (lane == 0) {
        s_warp[warp][0] = n_sure;
        s_warp[warp][1] = n_tie;
    }
    __syncthreads();
    n_sure = 0;
    n_tie  = 0;
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        n_sure += w < warp ? s_warp[w][0] : 0;
        n_tie  += w < warp ? s_warp[w][1] : 0;
    }
    qwen4_each_score<n_ahead>(score, begin + lane, end, WARP_SIZE, [&](const int i, const float v) {
        bool sure, tie;
        look(i, v, sure, tie);
        const uint32_t m_sure = ggml_cuda_ballot(sure);
        const uint32_t m_tie  = ggml_cuda_ballot(tie);
        const int      ties   = n_tie + __popc(m_tie & below); // in front of this one
        if (sure || (tie && ties < n_left)) {
            picks[n_sure + __popc(m_sure & below) + min(ties, n_left)] = i;
        }
        n_sure += __popc(m_sure);
        n_tie  += __popc(m_tie);
    });
    __syncthreads();
}

// The old blocks that a token looks back at, in one job: the scores of all blocks as lightning_indexer_kernel_vec, with the
// keys straight from the cache, then the best ones and the lists of their cells as top_k_rows_kernel.
// A CUDA block scores 64 blocks for one token. The last one of a token makes the lists.
__launch_bounds__(QWEN4_INDEX_THREADS, 1)
static __global__ void qwen4_index_select(const qwen4_index_args a) {
    constexpr int n_warps         = QWEN4_INDEX_THREADS/WARP_SIZE;
    constexpr int blocks_per_warp = QWEN4_INDEX_KEYS/n_warps;

    ggml_cuda_pdl_lc();

    const int tid   = threadIdx.x;
    const int warp  = tid/WARP_SIZE;
    const int lane  = tid % WARP_SIZE;
    const int it    = blockIdx.y;
    const int first = blockIdx.x*QWEN4_INDEX_KEYS;

    __shared__ float s_score[QWEN4_INDEX_KEYS];
    __shared__ int   s_last;
    __shared__ int   s_picks[QWEN4_INDEX_TOP];
    __shared__ qwen4_pick_shared s_pick;

    ggml_cuda_pdl_sync();

    // a warp has the 128 values of a key
    float4 q[QWEN4_INDEX_HEADS];
    float4 k[blocks_per_warp];
    int    cell[blocks_per_warp];
#pragma unroll
    for (int h = 0; h < QWEN4_INDEX_HEADS; ++h) {
        q[h] = ((const float4 *) (a.q + it*a.s_q2 + h*a.s_q1))[lane];
    }
#pragma unroll
    for (int i = 0; i < blocks_per_warp; ++i) {
        cell[i] = a.pool_cell[first + warp*blocks_per_warp + i];
    }
#pragma unroll
    for (int i = 0; i < blocks_per_warp; ++i) {
        const half2 * key = (const half2 *) (a.keys + cell[i]*a.s_keys) + 2*lane;
        const float2 lo = __half22float2(key[0]);
        const float2 hi = __half22float2(key[1]);
        k[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }

    float score[blocks_per_warp] = { 0.0f };
#pragma unroll
    for (int h = 0; h < QWEN4_INDEX_HEADS; ++h) {
#pragma unroll
        for (int i = 0; i < blocks_per_warp; ++i) {
            float qk = 0.0f;
            ggml_cuda_mad(qk, q[h].x, k[i].x);
            ggml_cuda_mad(qk, q[h].y, k[i].y);
            ggml_cuda_mad(qk, q[h].z, k[i].z);
            ggml_cuda_mad(qk, q[h].w, k[i].w);
            qk = warp_reduce_sum(qk);
            if (lane == 0) {
                qk = (qk > 0.0f) ? qk : 0.0f;
                score[i] += qk * a.weight;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < blocks_per_warp; ++i) {
            const int ib = warp*blocks_per_warp + i;
            s_score[ib] = score[i] + __half2float(a.pool_mask[it*a.s_pool_mask + first + ib]);
        }
    }
    __syncthreads();
    if (tid < QWEN4_INDEX_KEYS) {
        a.score[it*a.s_score + first + tid] = s_score[tid];
        // before this block is counted
        cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
    }
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> n_done(a.n_done[it]);
        const bool last = n_done.fetch_add(1, cuda::memory_order_acq_rel) == (int) gridDim.x - 1;
        if (last) {
            a.n_done[it] = 0; // for the next job, no other block uses it any more
        }
        s_last = last;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }

    const float * scores = a.score + it*a.s_score;
    if (a.n_pool > 8*QWEN4_INDEX_THREADS) {
        qwen4_pick_blocks<32>(s_pick, scores, a.n_pool, a.n_top, false, s_picks, tid);
    } else {
        qwen4_pick_blocks<8>(s_pick, scores, a.n_pool, a.n_top, a.network, s_picks, tid);
    }

    const int n_listed = a.n_top*QWEN4_INDEX_CELLS;
    for (int i = tid; i < a.n_res; i += QWEN4_INDEX_THREADS) {
        int32_t c = -1;
        if (i < n_listed) {
            const int ib = s_picks[i/QWEN4_INDEX_CELLS];
            if (scores[ib] > -INFINITY) {
                c = a.blocks[ib*a.s_blocks + i % QWEN4_INDEX_CELLS];
            }
        } else if (i < n_listed + a.n_extra) {
            c = a.extra[it*a.s_extra + i - n_listed];
        }
        if (c < 0 || c >= a.n_kv) {
            c = -1;
        }
        a.rows[it*a.s_rows + i] = c;
        a.sel [it*a.s_sel  + i] = ggml_cuda_cast<half>(c >= 0 ? 0.0f : -INFINITY);
    }
}

// ---- the start of a look-back layer

static constexpr int QWEN4_LOOK_IN_MAX_ROWS = 4; // tokens, more go through other matmuls with another order of the sums

struct qwen4_look_in_args {
    const char *       v;     // [2048, 512] Q8_0, the values
    const char *       k;     // the keys
    const nv_bfloat16 * ik;   // [2048, 128], the keys of the index
    const block_q8_1 * y;     // the input as q8_1 rows and as F32
    const float *      x;
    int64_t            s_x;
    half *             v_dst; // rows of the caches, row v_row[token]
    const int64_t *    v_row;
    int64_t            s_v;
    half *             ik_dst;
    const int64_t *    ik_row;
    int64_t            s_ik;
    float *            k_dst;
    int64_t            s_k;
    int                n_tokens;
};

// two rows of mul_mat_vec_q for Q8_0 rows of 2048 values, see qwen4_beta_alpha_block. The results go to lane i for row i.
template <int n_tokens, bool groups>
static __device__ __forceinline__ void qwen4_q8_rows(float (&res)[n_tokens][2], const char * weights, const block_q8_1 * y, const int row0, const int tid, const int t0, const int nt) {
    constexpr int n_warps = QWEN4_THREADS/WARP_SIZE;
    constexpr int n_iters = QWEN4_N_EMBD/(8*QWEN4_THREADS);
    constexpr int n_rows  = 2;
    const int kqs = 2*(tid % 4);

    mmvq_q8_row w[n_iters][n_rows];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
            mmvq_q8_load_row(w[k][i], weights, (row0 + i)*(QWEN4_N_EMBD/32) + k*8*n_warps + tid/4, kqs);
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    mmvq_q8_col c[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            mmvq_q8_load_col(c[k][j], y + (t0 + (groups ? min(j, nt - 1) : j))*(QWEN4_N_EMBD/32) + k*8*n_warps + tid/4, kqs);
        }
    }
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
            res[j][i] = 0.0f;
#pragma unroll
            for (int k = 0; k < n_iters; ++k) {
                res[j][i] += mmvq_q8_dot(w[k][i], c[k][j]);
            }
        }
    }

    __shared__ float s_tmp[n_warps - 1][n_tokens][n_rows][WARP_SIZE];
    const int warp = tid/WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
            for (int i = 0; i < n_rows; ++i) {
                s_tmp[warp - 1][j][i][lane] = res[j][i];
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
#pragma unroll
            for (int l = 0; l < n_warps - 1; ++l) {
                res[j][i] += s_tmp[l][j][i][lane];
            }
            res[j][i] = warp_reduce_sum(res[j][i]);
        }
    }
}

// one row of mul_mat_vec_f for BF16 rows of 2048 values, see qwen4_share_block. Thread 0 has the results.
template <int n_tokens, bool groups>
static __device__ __forceinline__ void qwen4_bf16_row(float (&res)[n_tokens], const nv_bfloat16 * weights, const float * y, const int64_t s_y, const int tid, const int t0, const int nt) {
    constexpr int n_iters = 4;
    constexpr int threads = 2*QWEN4_THREADS;

    nv_bfloat162 w[2][n_iters];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
            w[h][k] = ((const nv_bfloat162 *) weights)[tid + h*QWEN4_THREADS + k*threads];
        }
    }

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float2 x[2][n_iters][n_tokens];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
                x[h][k][j] = ((const float2 *) (y + (t0 + (groups ? min(j, nt - 1) : j))*s_y))[tid + h*QWEN4_THREADS + k*threads];
            }
        }
    }

    __shared__ float s_sum[n_tokens][threads/WARP_SIZE];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < n_iters; ++k) {
                ggml_cuda_mad(sum, w[h][k].x, x[h][k][j].x);
                ggml_cuda_mad(sum, w[h][k].y, x[h][k][j].y);
            }
            sum = warp_reduce_sum(sum);
            if (tid % WARP_SIZE == 0) {
                s_sum[j][tid/WARP_SIZE + h*(QWEN4_THREADS/WARP_SIZE)] = sum;
            }
        }
    }
    __syncthreads();
    if (tid >= WARP_SIZE) {
        return;
    }
#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
        res[j] = tid < threads/WARP_SIZE ? s_sum[j][tid] : 0.0f;
        res[j] = warp_reduce_sum(res[j]);
    }
}

// The small matmuls of a look-back layer: values and index keys go straight into their caches, the keys to the next job.
template <int n_tokens, bool groups = false>
__launch_bounds__(QWEN4_THREADS, 1)
static __global__ void qwen4_look_in(const qwen4_look_in_args a) {
    constexpr int n_q8 = QWEN4_N_FF/2; // blocks for each of both Q8_0 matrices
    const int tid = threadIdx.x;
    const int ib  = blockIdx.x;
    const int t0 = groups ? blockIdx.y*n_tokens : 0;
    const int nt = groups ? min(n_tokens, a.n_tokens - t0) : n_tokens;

    if (ib < 2*n_q8) {
        const bool keys = ib >= n_q8;
        const int  row0 = 2*(keys ? ib - n_q8 : ib);
        float res[n_tokens][2];
        qwen4_q8_rows<n_tokens, groups>(res, keys ? a.k : a.v, a.y, row0, tid, t0, nt);
        if (tid < 2) {
#pragma unroll
            for (int j = 0; j < n_tokens; ++j) {
                if (groups && j >= nt) {
                    break;
                }
                const float val = tid == 0 ? res[j][0] : res[j][1];
                if (keys) {
                    a.k_dst[(t0 + j)*a.s_k + row0 + tid] = val;
                } else {
                    a.v_dst[a.v_row[t0 + j]*a.s_v + row0 + tid] = ggml_cuda_cast<half>(val);
                }
            }
        }
        return;
    }

    const int row = ib - 2*n_q8;
    float res[n_tokens];
    qwen4_bf16_row<n_tokens, groups>(res, a.ik + row*QWEN4_N_EMBD, a.x, a.s_x, tid, t0, nt);
    if (tid == 0) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            if (!groups || j < nt) {
                a.ik_dst[a.ik_row[t0 + j]*a.s_ik + row] = ggml_cuda_cast<half>(res[j]);
            }
        }
    }
}

struct qwen4_rope_args {
    float theta_scale;
    float freq_scale;
    float attn_factor;
    int   n_dims;
    int   sections[4];
};

// rows of values that are normed, multiplied with gamma and rotated: [n_cols, n_heads, n_tokens]
struct qwen4_norm_rope_args {
    const float *   x;
    const float *   gamma;
    float *         dst;     // or dst_half, a row of a cache for each token
    half *          dst_half;
    const int64_t * dst_row;
    int64_t         s_x1;
    int64_t         s_x2;
    int64_t         s_d1;
    int64_t         s_d2;
    float           eps;
    int             n_cols;
    int             n_heads;
    bool            wide;    // the sum of the squares as with 256 threads
};

struct qwen4_look_norm_args {
    qwen4_rope_args      rope;
    const int32_t *      pos;       // of the tokens
    int                  n_tokens;
    qwen4_norm_rope_args part[3];   // queries, keys, queries of the index
    // the mean of the keys of a new index block, normed and rotated
    const half *         ik;        // [128, cells]
    const int32_t *      ik_cell;   // [4*n_new]
    const int32_t *      new_pos;
    const float *        gamma;
    half *               pooled;    // [128, cells]
    const int64_t *      pooled_row;
    int64_t              s_ik;
    int64_t              s_pooled;
    float                scale;
    float                bias;
    float                eps;
    int                  n_new;
};

static constexpr int QWEN4_NORM_ROPE_THREADS = 64;

// the angle of a pair of values, as in rms_norm_mul_rope and rope_multi for IMROPE without YaRN and frequency factors
static __device__ __forceinline__ void qwen4_rope_angle(const qwen4_rope_args & r, const int32_t * pos, const int i0, const int channel, const int n_channels, float & cos_theta, float & sin_theta) {
    const int sect_dims = r.sections[0] + r.sections[1] + r.sections[2] + r.sections[3];
    const int sector    = (i0/2) % sect_dims;
    const int axis      = sector % 3 == 1 && sector < 3*r.sections[1] ? 1 : sector % 3 == 2 && sector < 3*r.sections[2] ? 2 : sector % 3 == 0 && sector < 3*r.sections[0] ? 0 : 3;
    const float theta_base = pos[channel + n_channels*axis]*powf(r.theta_scale, i0/2.0f);
    const float theta      = r.freq_scale * theta_base;
    cos_theta = cosf(theta) * r.attn_factor;
    sin_theta = sinf(theta) * r.attn_factor;
}

// a block has one row of 256 or 128 values
static __device__ __forceinline__ void qwen4_norm_rope_block(const qwen4_look_norm_args & a, const qwen4_norm_rope_args & p, const int head, const int it, const int tid, float * s_x) {
    constexpr int threads = QWEN4_NORM_ROPE_THREADS;
    const int warp   = tid/WARP_SIZE;
    const int lane   = tid % WARP_SIZE;
    const int n_vals = p.n_cols/threads; // of a thread

    __shared__ float s_sum[WARP_SIZE];

    const float * x = p.x + it*p.s_x2 + head*p.s_x1;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_vals) {
            v[k] = x[tid + k*threads];
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < n_vals) {
            s_x[tid + k*threads] = v[k];
        }
    }

    // a warp of the 256 threads has the values of one warp and one k here
    float sum = 0.0f;
    if (p.wide) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float part = warp_reduce_sum(__fmul_rn(v[k], v[k]));
            if (lane == 0) {
                s_sum[2*k + warp] = part;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < n_vals) {
                sum = fmaf(v[k], v[k], sum);
            }
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_sum[warp] = sum;
        }
    }
    __syncthreads();
    sum = lane < (p.wide ? 8 : 2) ? s_sum[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    const float scale = rsqrtf(sum/p.n_cols + p.eps);

    const int64_t row = p.dst_half != nullptr ? p.dst_row[it]*p.s_d2 : it*p.s_d2;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i0 = 2*(tid + k*threads);
        if (i0 >= p.n_cols) {
            break;
        }
        const bool turn = i0 < a.rope.n_dims;
        const int  ix0  = turn ? i0/2                   : i0;
        const int  ix1  = turn ? i0/2 + a.rope.n_dims/2 : i0 + 1;
        const float x0  = scale * s_x[ix0] * p.gamma[ix0];
        const float x1  = scale * s_x[ix1] * p.gamma[ix1];
        float r0 = x0;
        float r1 = x1;
        if (turn) {
            float cos_theta;
            float sin_theta;
            qwen4_rope_angle(a.rope, a.pos, i0, it, a.n_tokens, cos_theta, sin_theta);
            r0 = fmaf(x0, cos_theta, -__fmul_rn(x1, sin_theta));
            r1 = fmaf(x1, cos_theta,  __fmul_rn(x0, sin_theta));
        }
        if (p.dst_half != nullptr) {
            half * dst = p.dst_half + row + head*p.s_d1;
            dst[ix0] = ggml_cuda_cast<half>(r0);
            dst[ix1] = ggml_cuda_cast<half>(r1);
        } else {
            float * dst = p.dst + row + head*p.s_d1;
            dst[ix0] = r0;
            dst[ix1] = r1;
        }
    }
}

// the key of one new index block: the mean of the keys of its 4 cells as slice_mean_f32, then as rms_norm_f32 and rope_multi
static __device__ __forceinline__ void qwen4_pooled_block(const qwen4_look_norm_args & a, const int ib, const int tid, float * s_x) {
    constexpr int threads = QWEN4_NORM_ROPE_THREADS;
    __shared__ float s_scale;

    int32_t cell[QWEN4_INDEX_CELLS];
    float   v[QWEN4_INDEX_CELLS][2];
#pragma unroll
    for (int c = 0; c < QWEN4_INDEX_CELLS; ++c) {
        cell[c] = a.ik_cell[ib*QWEN4_INDEX_CELLS + c];
    }
#pragma unroll
    for (int c = 0; c < QWEN4_INDEX_CELLS; ++c) {
        v[c][0] = __half2float(a.ik[cell[c]*a.s_ik + tid]);
        v[c][1] = __half2float(a.ik[cell[c]*a.s_ik + tid + threads]);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float sum = v[0][k];
#pragma unroll
        for (int c = 1; c < QWEN4_INDEX_CELLS; ++c) {
            sum = __fadd_rn(sum, v[c][k]);
        }
        s_x[tid + k*threads] = fmaf(a.scale, sum, a.bias);
    }
    __syncthreads();
    if (tid < WARP_SIZE) {
        const float4 x = ((const float4 *) s_x)[tid];
        float sum = __fmul_rn(x.y, x.y);
        sum = fmaf(x.x, x.x, sum);
        sum = fmaf(x.z, x.z, sum);
        sum = fmaf(x.w, x.w, sum);
        sum = warp_reduce_sum(sum);
        if (tid == 0) {
            s_scale = rsqrtf(sum/(2*threads) + a.eps);
        }
    }
    __syncthreads();

    const float scale = s_scale;
    const int   i0    = 2*tid;
    const bool  turn  = i0 < a.rope.n_dims;
    const int   ix0   = turn ? i0/2                   : i0;
    const int   ix1   = turn ? i0/2 + a.rope.n_dims/2 : i0 + 1;
    const float x0    = scale * s_x[ix0] * a.gamma[ix0];
    const float x1    = scale * s_x[ix1] * a.gamma[ix1];
    float r0 = x0;
    float r1 = x1;
    if (turn) {
        float cos_theta;
        float sin_theta;
        qwen4_rope_angle(a.rope, a.new_pos, i0, ib, a.n_new, cos_theta, sin_theta);
        r0 = fmaf(x0, cos_theta, -__fmul_rn(x1, sin_theta));
        r1 = fmaf(x0, sin_theta,  __fmul_rn(x1, cos_theta)); // the compiler rounds this one the other way around in rope_multi
    }
    half * dst = a.pooled + a.pooled_row[ib]*a.s_pooled;
    dst[ix0] = ggml_cuda_cast<half>(r0);
    dst[ix1] = ggml_cuda_cast<half>(r1);
}

// All norms and rotations in front of the attention of a look-back layer. A block computes one row.
__launch_bounds__(QWEN4_NORM_ROPE_THREADS, 1)
static __global__ void qwen4_look_norm(const qwen4_look_norm_args a) {
    ggml_cuda_pdl_lc();
    __shared__ __align__(16) float s_x[256];
    const int tid = threadIdx.x;
    int       ib  = blockIdx.x;
    ggml_cuda_pdl_sync();

    for (int i = 0; i < 3; ++i) {
        const int n = a.part[i].n_heads*a.n_tokens;
        if (ib < n) {
            qwen4_norm_rope_block(a, a.part[i], ib % a.part[i].n_heads, ib/a.part[i].n_heads, tid, s_x);
            return;
        }
        ib -= n;
    }
    qwen4_pooled_block(a, ib, tid, s_x);
}

// ---- the nodes

static bool qwen4_is_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

// joined: launched or captured as one job. single: the nodes match, but something else does not allow it. More than 5 rows do not count.
struct qwen4_tail_count {
    const char *         name;
    std::atomic<int64_t> joined{0};
    std::atomic<int64_t> single{0};
};
static qwen4_tail_count qwen4_n_memory_in{"memory-in"};
static qwen4_tail_count qwen4_n_ffn_tail{"ffn-tail"};
static qwen4_tail_count qwen4_n_router{"router-top8"};
static qwen4_tail_count qwen4_n_index{"index-select"};
static qwen4_tail_count qwen4_n_look_in{"look-in"};
static qwen4_tail_count qwen4_n_look_norm{"look-norm"};

// The counters of the kernels whose last block does more, in the memory of the GPU. One set for each context, because contexts can compute at the same time.
static constexpr int QWEN4_COUNTER_ROUTER = 0;
static constexpr int QWEN4_COUNTER_INDEX  = 8; // one for each token

static std::mutex                                                 qwen4_counters_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, int *> qwen4_counters;

// only called where no CUDA graph is captured
static void qwen4_make_counters(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(qwen4_counters_mutex);
    int *& counters = qwen4_counters[ctx];
    if (counters == nullptr) {
        void * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, 128));
        CUDA_CHECK(cudaMemsetAsync(p, 0, 128, ctx->stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
        counters = (int *) p;
    }
}

static int * qwen4_get_counters(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(qwen4_counters_mutex);
    const auto it = qwen4_counters.find(ctx);
    return it == qwen4_counters.end() ? nullptr : it->second;
}

void ggml_cuda_qwen4_tail_end(const ggml_backend_cuda_context * ctx) {
    for (const qwen4_tail_count * c : { &qwen4_n_memory_in, &qwen4_n_ffn_tail, &qwen4_n_router, &qwen4_n_index, &qwen4_n_look_in, &qwen4_n_look_norm }) {
        if (c->joined + c->single > 0) {
            GGML_LOG_INFO("icepick: %s jobs launched or captured: %" PRId64 " joined, %" PRId64 " single\n", c->name, c->joined.load(), c->single.load());
        }
    }
    std::lock_guard<std::mutex> lock(qwen4_counters_mutex);
    const auto it = qwen4_counters.find(ctx);
    if (it != qwen4_counters.end()) {
        CUDA_CHECK(cudaFree(it->second));
        qwen4_counters.erase(it);
    }
}

// written for Blackwell, see icepick-cards.cuh for Ampere and Ada
static bool qwen4_tail_device_ok(const ggml_backend_cuda_context * ctx) {
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN && cc != GGML_CUDA_CC_GB10) || ggml_cuda_icepick_ampere_ada(cc)) && ctx->curr_stream_no == 0;
}

// a tensor that no job writes: its data can be read before the job in front has ended
static bool qwen4_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

// the next node at or after i that is a job, or n_nodes
static int qwen4_next_job(const ggml_cgraph * cgraph, int i) {
    while (i < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[i])) {
        ++i;
    }
    return i;
}

static bool qwen4_computed(const ggml_tensor * t) {
    return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// GET_ROWS of one row of F32 values: a copy of a pending row
static bool qwen4_is_row_copy(const ggml_tensor * t) {
    return t->op == GGML_OP_GET_ROWS && qwen4_computed(t) && qwen4_is_f32(t) && qwen4_is_f32(t->src[0]) && t->src[1]->type == GGML_TYPE_I32 &&
        ggml_nelements(t->src[1]) == 1 && ggml_nrows(t) == 1 && ggml_is_matrix(t->src[0]) && t->ne[0] % 4 == 0;
}

// the matmul of beta and alpha behind the convolution
static bool qwen4_is_beta_alpha(const ggml_tensor * t) {
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    return t->op == GGML_OP_MUL_MAT && qwen4_computed(t) && t->src[2] == nullptr && w->type == GGML_TYPE_Q8_0 && w->ne[0] == QWEN4_BA_COLS && w->ne[1] % QWEN4_BA_ROWS == 0 &&
        w->ne[1] <= 256 && ggml_is_matrix(w) && ggml_is_contiguous(w) && qwen4_is_f32(x) && ggml_is_matrix(x) && ggml_is_contiguous(x) && qwen4_is_f32(t) && ggml_is_matrix(t);
}

// 3 x GET_ROWS(pending k, v, gates and betas) -> the nodes of ggml_cuda_match_ssm_conv_hist [-> MUL_MAT(beta and alpha)], views in between
static int qwen4_try_memory_in(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    static const bool off = icepick_off("memory-in");
    if (off || !qwen4_is_row_copy(cgraph->nodes[i])) {
        return 0;
    }
    ggml_tensor * copies[3];
    int j = i;
    for (int s = 0; s < 3; ++s) {
        j = qwen4_next_job(cgraph, j);
        if (j >= cgraph->n_nodes || !qwen4_is_row_copy(cgraph->nodes[j])) {
            return 0;
        }
        copies[s] = cgraph->nodes[j++];
    }
    j = qwen4_next_job(cgraph, j);

    qwen4_memory_in_args a = {};
    const ggml_tensor * conv_w = nullptr;
    ggml_tensor *       silu   = nullptr;
    const int n_conv = j < cgraph->n_nodes ? ggml_cuda_match_ssm_conv_hist(cgraph, j, a.conv, conv_w, silu) : 0;
    if (n_conv == 0) {
        return 0;
    }
    const ggml_tensor * win   = cgraph->nodes[j];     // GET_ROWS(history, columns)
    const ggml_tensor * cat   = cgraph->nodes[j + 1]; // CONCAT(window, x)
    const ggml_tensor * store = cgraph->nodes[j + 4]; // the part of the history that is written

    int last = j + n_conv;
    j = qwen4_next_job(cgraph, last + 1);
    ggml_tensor *       ba       = j < cgraph->n_nodes && qwen4_is_beta_alpha(cgraph->nodes[j]) ? cgraph->nodes[j] : nullptr;
    const int64_t       n_tokens = silu->ne[1];
    const ggml_tensor * hist     = win->src[0];
    const ggml_tensor * cols     = win->src[1];
    const ggml_tensor * x        = cat->src[1];

    const bool groups = ggml_cuda_row_groups(n_tokens);
    if (!qwen4_tail_rows_ok(n_tokens)) {
        return 0;
    }
    // the matmul takes part if its input has been converted to q8_1 rows by the job that computed it
    const ggml_tensor * scratch = ba ? ggml_cuda_convert_scratch(ba->src[1]) : nullptr;
    const void *        rows    = ba ? ggml_cuda_convert_lookup(*ctx, ba->src[1], GGML_TYPE_Q8_1) : nullptr;
    if (ba != nullptr && (ba->ne[1] != n_tokens || !qwen4_tail_rows_ok(n_tokens, QWEN4_BA_MAX_ROWS) || rows == nullptr || scratch == nullptr || !qwen4_is_weight(ba->src[0]) ||
            ggml_cuda_should_use_mmq_few(ba->src[0], ba->src[1], nullptr, ba, ggml_cuda_info().devices[ctx->device].cc))) {
        ba = nullptr;
    }

    // one sequence, and the layouts that the kernel reads in pieces of 16 bytes
    bool ok = silu->ne[2] == 1 && silu->ne[0] % QWEN4_THREADS == 0 && a.conv.cols != nullptr && conv_w->nb[1] == 4*sizeof(float) &&
        qwen4_is_weight(conv_w) && ggml_cuda_is_aligned(conv_w, 16);
    for (const ggml_tensor * t : copies) {
        ok = ok && ggml_cuda_is_aligned(t, 16) && ggml_cuda_is_aligned(t->src[0], 16);
    }

    // no part may write what another one reads or writes, except that a thread of the convolution stores into its own history
    const ggml_tensor * outs[] = { copies[0], copies[1], copies[2], silu, store, ba };
    const ggml_tensor * ins[]  = { copies[0]->src[0], copies[1]->src[0], copies[2]->src[0], copies[0]->src[1], copies[1]->src[1], copies[2]->src[1], hist, cols, x, scratch };
    const int n_outs = ba ? 6 : 5;
    const int n_ins  = ba ? 10 : 9;
    for (int o = 0; o < n_outs; ++o) {
        for (int k = 0; k < n_ins; ++k) {
            ok = ok && ((outs[o] == store && ins[k] == hist) || !ggml_cuda_tensors_overlap(outs[o], ins[k]));
        }
        for (int k = 0; k < o; ++k) {
            ok = ok && !ggml_cuda_tensors_overlap(outs[o], outs[k]);
        }
    }
    if (!ok) {
        qwen4_n_memory_in.single++;
        return 0;
    }
    qwen4_n_memory_in.joined++;

    a.conv_w          = (const float *) conv_w->data;
    a.conv_dst        = (float *) silu->data;
    a.conv_stride_dst = silu->nb[1]/sizeof(float);
    a.n_conv          = (int) (silu->ne[0]/QWEN4_THREADS);
    if (ba != nullptr) {
        a.ba            = (const char *) ba->src[0]->data;
        a.ba_y          = (const block_q8_1 *) rows;
        a.ba_dst        = (float *) ba->data;
        a.ba_stride_dst = ba->nb[1]/sizeof(float);
        a.n_ba          = (int) (ba->ne[0]/QWEN4_BA_ROWS)*qwen4_n_groups(n_tokens);
        last            = j;
    }
    a.n_tokens = (int) n_tokens;
    int n_blocks = a.n_conv + a.n_ba;
    for (int s = 0; s < 3; ++s) {
        const ggml_tensor * t = copies[s];
        a.copies[s] = { (const float *) t->src[0]->data, (const int32_t *) t->src[1]->data, (float *) t->data, (int64_t) (t->src[0]->nb[1]/sizeof(float)), t->ne[0] };
        n_blocks += (int) ((t->ne[0] + QWEN4_COPY_VALUES - 1)/QWEN4_COPY_VALUES);
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(n_blocks), dim3(QWEN4_THREADS), 0, ctx->stream());
    if (groups) {
        switch (n_tokens) {
            case 5: ggml_cuda_kernel_launch(qwen4_memory_in<5, true>, launch_params, a); break;
            case 6: ggml_cuda_kernel_launch(qwen4_memory_in<6, true>, launch_params, a); break;
            case 7: ggml_cuda_kernel_launch(qwen4_memory_in<7, true>, launch_params, a); break;
            case 8: ggml_cuda_kernel_launch(qwen4_memory_in<8, true>, launch_params, a); break;
            default: GGML_ABORT("fatal error");
        }
        return last - i;
    }
    switch (n_tokens) {
        case 1: ggml_cuda_kernel_launch(qwen4_memory_in<1>, launch_params, a); break;
        case 2: ggml_cuda_kernel_launch(qwen4_memory_in<2>, launch_params, a); break;
        case 3: ggml_cuda_kernel_launch(qwen4_memory_in<3>, launch_params, a); break;
        case 4: ggml_cuda_kernel_launch(qwen4_memory_in<4>, launch_params, a); break;
        case 5: ggml_cuda_kernel_launch(qwen4_memory_in<5>, launch_params, a); break;
        default: GGML_ABORT("fatal error");
    }
    return last - i;
}

// the weighted sum of the experts -> MUL_MAT(gate), MUL_MAT(up), GLU, MUL_MAT(down) of the shared expert -> MUL_MAT(share)
// -> SIGMOID -> MUL -> ADD, views in between
struct qwen4_ffn_tail_match {
    ggml_cuda_moe_weighted_reduction_match moe;
    ggml_tensor * gate;
    ggml_tensor * up;
    ggml_tensor * glu;
    ggml_tensor * down;
    ggml_tensor * share;
    ggml_tensor * add;
};

// returns the number of nodes after i, or 0; only checks that do not depend on the number of tokens
static int qwen4_match_ffn_tail(const ggml_cgraph * cgraph, const int i, qwen4_ffn_tail_match & m) {
    static const bool off = icepick_off("ffn-tail");
    if (off || cgraph->nodes[i]->op != GGML_OP_MUL || !ggml_cuda_match_moe_weighted_reduction(cgraph, i, m.moe) || m.moe.expert_scale != nullptr) {
        return 0;
    }
    constexpr ggml_op ops_shared[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    constexpr int     n_shared     = sizeof(ops_shared)/sizeof(ops_shared[0]);

    int     idxs[31];
    ggml_op ops[31];
    int     n = 0;
    if (m.moe.node_count + n_shared > 31) {
        return 0;
    }
    for (; n < m.moe.node_count; ++n) {
        idxs[n] = i + n;
        ops[n]  = cgraph->nodes[i + n]->op;
    }
    ggml_tensor * nd[n_shared];
    int j = i + m.moe.node_count;
    for (int k = 0; k < n_shared; ++k, ++j) {
        j = qwen4_next_job(cgraph, j);
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops_shared[k]) {
            return 0;
        }
        nd[k]   = cgraph->nodes[j];
        idxs[n] = j;
        ops[n]  = ops_shared[k];
        n++;
    }
    const int last = j - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &last, 1)) {
        return 0;
    }

    m.glu   = nd[2];
    m.gate  = m.glu->src[0];
    m.up    = m.glu->src[1];
    m.down  = nd[3];
    m.share = nd[4];
    m.add   = nd[7];
    const ggml_tensor * sig = nd[5];
    const ggml_tensor * mul = nd[6];
    const ggml_tensor * x   = m.gate->src[1];
    if (!((m.gate == nd[0] && m.up == nd[1]) || (m.gate == nd[1] && m.up == nd[0])) || ggml_get_glu_op(m.glu) != GGML_GLU_OP_SWIGLU || m.up->src[1] != x ||
            m.down->src[1] != m.glu || m.share->src[1] != x || sig->src[0] != m.share || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            mul->src[0] != m.down || mul->src[1] != sig || m.add->src[0] != m.moe.dst || m.add->src[1] != mul) {
        return 0;
    }
    for (const ggml_tensor * t : { m.moe.experts, m.moe.weights, (const ggml_tensor *) m.moe.dst, x, (const ggml_tensor *) m.gate, (const ggml_tensor *) m.up, (const ggml_tensor *) m.glu,
            (const ggml_tensor *) m.down, (const ggml_tensor *) m.share, sig, mul, (const ggml_tensor *) m.add }) {
        if (!qwen4_is_f32(t)) {
            return 0;
        }
    }
    const auto is_matrix = [](const ggml_tensor * mm, const ggml_type type, const int64_t ne0, const int64_t ne1) {
        const ggml_tensor * w = mm->src[0];
        return mm->src[2] == nullptr && w->type == type && w->ne[0] == ne0 && w->ne[1] == ne1 && ggml_is_matrix(w) && ggml_is_contiguous(w);
    };
    if (!is_matrix(m.gate, GGML_TYPE_Q8_0, QWEN4_N_EMBD, QWEN4_N_FF) || !is_matrix(m.up, GGML_TYPE_Q8_0, QWEN4_N_EMBD, QWEN4_N_FF) ||
            !is_matrix(m.down, GGML_TYPE_Q8_0, QWEN4_N_FF, QWEN4_N_EMBD) || !is_matrix(m.share, GGML_TYPE_F32, QWEN4_N_EMBD, 1)) {
        return 0;
    }
    if (!ggml_is_matrix(x) || !ggml_is_contiguous(x) || !ggml_is_matrix(m.add) || !ggml_is_contiguous(m.glu) || m.moe.experts->ne[0] != QWEN4_N_EMBD ||
            m.moe.experts->ne[1] != QWEN4_N_USED || m.moe.experts->ne[3] != 1 || m.moe.experts->ne[2] != m.add->ne[1] || !ggml_are_same_shape(m.add, m.moe.dst)) {
        return 0;
    }
    return last - i;
}

static int qwen4_try_ffn_tail(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    qwen4_ffn_tail_match m;
    const int n = qwen4_match_ffn_tail(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * x        = m.gate->src[1];
    const int64_t       n_tokens = m.add->ne[1];
    const bool groups   = ggml_cuda_row_groups(n_tokens);
    const int  n_groups = qwen4_n_groups(n_tokens);
    if (!qwen4_tail_rows_ok(n_tokens, QWEN4_FFN_MAX_ROWS)) {
        return 0;
    }

    const ggml_tensor * scratch = ggml_cuda_convert_scratch(x);
    const void *        rows    = ggml_cuda_convert_lookup(*ctx, x, GGML_TYPE_Q8_1);
    const int           cc      = ggml_cuda_info().devices[ctx->device].cc;

    bool ok = scratch != nullptr && rows != nullptr && ggml_cuda_is_aligned(m.down->src[0], 16) && ggml_cuda_is_aligned(m.glu, 16);
    for (const ggml_tensor * mm : { m.gate, m.up, m.down, m.share }) {
        ok = ok && qwen4_is_weight(mm->src[0]) && !ggml_cuda_should_use_mmq_few(mm->src[0], mm->src[1], nullptr, mm, cc);
    }
    // with 4 tokens the share goes through cuBLAS, which adds up in another order: then its matmul stays a job of its own
    const bool with_share = groups || ggml_cuda_should_use_mmvf(m.share->src[0], GGML_TYPE_F32, GGML_TYPE_F32, cc, WARP_SIZE, n_tokens, false);
    // the first job writes glu and share, the second one add
    const auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) { return ggml_cuda_tensors_overlap(a, b); };
    if (ok) {
        for (const ggml_tensor * t : { x, scratch, m.moe.experts, m.moe.weights }) {
            ok = ok && !overlap(m.glu, t) && !overlap(m.share, t);
        }
        for (const ggml_tensor * t : { (const ggml_tensor *) m.glu, (const ggml_tensor *) m.share, m.moe.experts, m.moe.weights }) {
            ok = ok && !overlap(m.add, t);
        }
        ok = ok && !overlap(m.glu, m.share);
    }
    if (!ok) {
        qwen4_n_ffn_tail.single++;
        return 0;
    }
    qwen4_n_ffn_tail.joined++;

    qwen4_shared_in_args in = {};
    in.gate    = (const char *) m.gate->src[0]->data;
    in.up      = (const char *) m.up->src[0]->data;
    in.y       = (const block_q8_1 *) rows;
    in.x       = (const float *) x->data;
    in.w       = (const float *) m.share->src[0]->data;
    in.glu     = (float *) m.glu->data;
    in.share   = (float *) m.share->data;
    in.s_x     = x->nb[1]/sizeof(float);
    in.s_share = m.share->nb[1]/sizeof(float);
    const ggml_cuda_kernel_launch_params in_params = ggml_cuda_kernel_launch_params(dim3(QWEN4_N_FF/2 + with_share, n_groups), dim3(QWEN4_THREADS), 0, ctx->stream());
    in.n_tokens = (int) n_tokens;
    switch (groups ? 0 : n_tokens) {
        case 0: ggml_cuda_kernel_launch(qwen4_shared_in<QWEN4_GROUP, true>, in_params, in); break;
        case 1: ggml_cuda_kernel_launch(qwen4_shared_in<1>, in_params, in); break;
        case 2: ggml_cuda_kernel_launch(qwen4_shared_in<2>, in_params, in); break;
        case 3: ggml_cuda_kernel_launch(qwen4_shared_in<3>, in_params, in); break;
        case 4: ggml_cuda_kernel_launch(qwen4_shared_in<4>, in_params, in); break;
        default: GGML_ABORT("fatal error");
    }

    if (!with_share) {
        ggml_cuda_op_mul_mat(*ctx, m.share);
    }

    qwen4_ffn_tail_args tail = {};
    tail.down    = (const char *) m.down->src[0]->data;
    tail.glu     = in.glu;
    tail.share   = in.share;
    tail.experts = (const float *) m.moe.experts->data;
    tail.weights = (const float *) m.moe.weights->data;
    tail.dst     = (float *) m.add->data;
    tail.s_share = in.s_share;
    tail.s_dst   = m.add->nb[1]/sizeof(float);
    tail.zero    = 0.0f;
    tail.n_tokens = (int) n_tokens;
    const ggml_cuda_kernel_launch_params tail_params = ggml_cuda_kernel_launch_params(dim3(QWEN4_N_EMBD/WARP_SIZE, n_groups), dim3(WARP_SIZE, groups ? QWEN4_GROUP : n_tokens), 0, ctx->stream());
    ggml_cuda_kernel_launch(groups ? qwen4_ffn_tail<true> : qwen4_ffn_tail<false>, tail_params, tail);
    return n;
}

// MUL_MAT(router) -> SOFT_MAX -> RESHAPE -> ARGSORT -> VIEW(ids) -> GET_ROWS -> RESHAPE -> SUM_ROWS -> CLAMP -> DIV -> RESHAPE(weights)
struct qwen4_router_match {
    ggml_tensor * logits;
    ggml_tensor * ids;
    ggml_tensor * clamp;
    ggml_tensor * weights;
};

// returns the number of nodes after i, or 0; only checks that do not depend on the number of tokens
static int qwen4_match_router(const ggml_cgraph * cgraph, const int i, qwen4_router_match & m) {
    static const bool off = icepick_off("router-top8");
    constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    if (off || i + n > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i + 1]->op != GGML_OP_SOFT_MAX) {
        return 0;
    }
    int idxs[n];
    for (int k = 0; k < n; ++k) {
        idxs[k] = i + k;
    }
    const int outs[] = { i + 4, i + n - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, 2)) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes + i;
    const ggml_tensor * w     = nd[0]->src[0];
    const ggml_tensor * x     = nd[0]->src[1];
    const ggml_tensor * probs = nd[1];
    float max_bias;
    float scale;
    memcpy(&scale,    (const float *) probs->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) probs->op_params + 1, sizeof(float));
    if (probs->src[0] != nd[0] || probs->src[1] != nullptr || probs->src[2] != nullptr || scale != 1.0f || max_bias != 0.0f || nd[2]->src[0] != probs ||
            nd[3]->src[0] != probs || ggml_get_op_params_i32(nd[3], 0) != GGML_SORT_ORDER_DESC || nd[4]->src[0] != nd[3] || nd[4]->view_offs != 0 ||
            nd[5]->src[0] != nd[2] || nd[5]->src[1] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] ||
            nd[9]->src[0] != nd[6] || nd[9]->src[1] != nd[8] || nd[10]->src[0] != nd[9]) {
        return 0;
    }
    for (const ggml_tensor * t : { w, x, (const ggml_tensor *) nd[0], probs, (const ggml_tensor *) nd[5], (const ggml_tensor *) nd[9], (const ggml_tensor *) nd[10] }) {
        if (!qwen4_is_f32(t)) {
            return 0;
        }
    }
    const ggml_tensor * ids     = nd[4];
    const ggml_tensor * weights = nd[10];
    if (nd[0]->src[2] != nullptr || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || w->ne[0] != QWEN4_N_EMBD || w->ne[1] != QWEN4_N_EXPERT ||
            !ggml_is_matrix(x) || !ggml_is_matrix(nd[0]) || !ggml_is_contiguous(nd[0]) || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] != QWEN4_N_EXPERT*sizeof(int32_t) || ids->ne[0] != QWEN4_N_USED || !ggml_is_matrix(ids) || !ggml_is_contiguous(weights) ||
            ggml_nelements(weights) != ggml_nelements(ids)) {
        return 0;
    }
    m = { nd[0], nd[4], nd[8], nd[10] };
    return n - 1;
}

static int qwen4_try_router(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    qwen4_router_match m;
    const int n = qwen4_match_router(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * w        = m.logits->src[0];
    const ggml_tensor * x        = m.logits->src[1];
    const int64_t       n_tokens = x->ne[1];
    const bool groups = ggml_cuda_row_groups(n_tokens);
    if (!qwen4_tail_rows_ok(n_tokens)) {
        return 0;
    }
    int *     counters = qwen4_get_counters(ctx);
    const int cc       = ggml_cuda_info().devices[ctx->device].cc;

    // the last block has read all scores before it writes its results, which can have their memory
    const bool ok = counters != nullptr && qwen4_is_weight(w) && (groups || ggml_cuda_should_use_mmvf(w, GGML_TYPE_F32, GGML_TYPE_F32, cc, WARP_SIZE, n_tokens, false)) &&
        !ggml_cuda_tensors_overlap(m.logits, x) && !ggml_cuda_tensors_overlap(m.ids, x) && !ggml_cuda_tensors_overlap(m.weights, x) && !ggml_cuda_tensors_overlap(m.ids, m.weights);
    if (!ok) {
        qwen4_n_router.single++;
        return 0;
    }
    qwen4_n_router.joined++;

    static const bool early = !icepick_off("router-early");
    qwen4_router_args a = {};
    a.w       = (const float *) w->data;
    a.x       = (const float *) x->data;
    a.logits  = (float *) m.logits->data;
    a.weights = (float *) m.weights->data;
    a.ids     = (int32_t *) m.ids->data;
    a.n_done  = counters + QWEN4_COUNTER_ROUTER;
    a.s_x     = x->nb[1]/sizeof(float);
    a.clamp   = ggml_get_op_params_f32(m.clamp, 0);
    a.early   = early;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(QWEN4_N_EXPERT), dim3(QWEN4_ROUTER_THREADS), 0, ctx->stream());
    switch (n_tokens) {
        case 1: ggml_cuda_kernel_launch(qwen4_router<1>, launch_params, a); break;
        case 2: ggml_cuda_kernel_launch(qwen4_router<2>, launch_params, a); break;
        case 3: ggml_cuda_kernel_launch(qwen4_router<3>, launch_params, a); break;
        case 4: ggml_cuda_kernel_launch(qwen4_router<4>, launch_params, a); break;
        case 5: ggml_cuda_kernel_launch(qwen4_router<5>, launch_params, a); break;
        case 6: ggml_cuda_kernel_launch(qwen4_router<6>, launch_params, a); break;
        case 7: ggml_cuda_kernel_launch(qwen4_router<7>, launch_params, a); break;
        case 8: ggml_cuda_kernel_launch(qwen4_router<8>, launch_params, a); break;
        default: GGML_ABORT("fatal error");
    }
    return n;
}

// GET_ROWS(pooled keys) -> RESHAPE -> FILL(weights) -> LIGHTNING_INDEXER -> TOP_K -> two internal ops: the lists of cells and
// their mask, views in between
struct qwen4_index_match {
    ggml_tensor * keys;  // the GET_ROWS
    ggml_tensor * fill;
    ggml_tensor * score;
    ggml_tensor * top_k;
    ggml_tensor * rows;
    ggml_tensor * sel;
    ggml_tensor * last;
};

// returns the number of nodes after i, or 0; only checks that do not depend on the number of tokens and blocks
static int qwen4_match_index(const ggml_cgraph * cgraph, const int i, qwen4_index_match & m) {
    static const bool off = icepick_off("index-select");
    const ggml_tensor * keys = cgraph->nodes[i];
    if (off || keys->op != GGML_OP_GET_ROWS || !qwen4_is_f32(keys) || keys->src[0]->type != GGML_TYPE_F16 || keys->ne[0] != 4*WARP_SIZE) {
        return 0;
    }
    constexpr ggml_op ops_jobs[] = { GGML_OP_GET_ROWS, GGML_OP_FILL, GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K, GGML_OP_CUSTOM, GGML_OP_CUSTOM };
    constexpr int     n_jobs     = sizeof(ops_jobs)/sizeof(ops_jobs[0]);
    int     idxs[n_jobs + 1];
    ggml_op ops[n_jobs + 1];
    int     n = 0;
    int     j = i;
    int     jobs[n_jobs];
    for (int k = 0; k < n_jobs; ++k, ++j) {
        // the reshape of the keys is elided too, the other views are of tensors outside
        for (; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == keys && n == 1) {
                idxs[n]  = j;
                ops[n++] = GGML_OP_RESHAPE;
            }
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops_jobs[k]) {
            return 0;
        }
        jobs[k]  = j;
        idxs[n]  = j;
        ops[n++] = ops_jobs[k];
    }
    const int outs[] = { jobs[2], jobs[4], jobs[5] };
    if (n != n_jobs + 1 || !ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outs, 3)) {
        return 0;
    }
    m.keys  = cgraph->nodes[jobs[0]];
    m.fill  = cgraph->nodes[jobs[1]];
    m.score = cgraph->nodes[jobs[2]];
    m.top_k = cgraph->nodes[jobs[3]];
    m.rows  = cgraph->nodes[jobs[4]];
    m.sel   = cgraph->nodes[jobs[5]];
    m.last  = m.sel;
    if (m.rows->type != GGML_TYPE_I32) {
        std::swap(m.rows, m.sel);
    }
    for (const ggml_tensor * t : { m.rows, m.sel }) {
        const char * id = ggml_internal_op_id(t);
        if (id == nullptr || strcmp(id, "ggml_internal_top_k_rows") != 0) {
            return 0;
        }
    }
    const ggml_tensor * q = m.score->src[0];
    if (!ggml_cuda_top_k_rows_with_mask_supported(m.rows, m.sel) || m.rows->src[0] != m.top_k || m.rows->src[1] != m.score || m.rows->src[2] == nullptr || m.rows->src[3] == nullptr ||
            m.top_k->src[0] != m.score || m.score->src[1] != cgraph->nodes[idxs[1]] || m.score->src[2] != m.fill || m.score->src[3] == nullptr ||
            m.score->src[3]->type != GGML_TYPE_F16 || !qwen4_is_f32(q) || !qwen4_is_f32(m.score) || q->ne[0] != 4*WARP_SIZE || q->ne[1] != QWEN4_INDEX_HEADS || q->ne[3] != 1 ||
            ggml_get_op_params_f32(m.fill, 0) <= 0.0f || m.rows->src[2]->ne[0] != QWEN4_INDEX_CELLS) {
        return 0;
    }
    return j - 1 - i;
}

static int qwen4_try_index(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    qwen4_index_match m;
    const int n = qwen4_match_index(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * cache     = m.keys->src[0];
    const ggml_tensor * pool_cell = m.keys->src[1];
    const ggml_tensor * q         = m.score->src[0];
    const ggml_tensor * pool_mask = m.score->src[3];
    const ggml_tensor * blocks    = m.rows->src[2];
    const ggml_tensor * extra     = m.rows->src[3];
    const int64_t       n_tokens  = q->ne[2];
    const int64_t       n_pool    = m.score->ne[0];
    const int64_t       n_top     = m.top_k->ne[0];
    if (!qwen4_tail_rows_ok(n_tokens)) {
        return 0;
    }

    static const bool only_pairs = icepick_off("index-512"); // only up to 128 blocks, as before
    int * counters = qwen4_get_counters(ctx);
    bool ok = counters != nullptr && n_pool % QWEN4_INDEX_KEYS == 0 && n_pool <= UINT16_MAX && n_top <= (only_pairs ? QWEN4_INDEX_PAIRS : QWEN4_INDEX_TOP) && (n_top == n_pool || n_pool > (n_top <= QWEN4_INDEX_PAIRS ? QWEN4_INDEX_PAIRS : QWEN4_INDEX_TOP)) &&
        ggml_is_matrix(cache) && cache->nb[0] == sizeof(half) && cache->nb[1] % 16 == 0 && (uintptr_t) cache->data % 4 == 0 && ggml_cuda_is_aligned(q, 16) &&
        pool_cell->type == GGML_TYPE_I32 && pool_cell->nb[0] == sizeof(int32_t) && ggml_nelements(pool_cell) == n_pool && ggml_nelements(m.keys) == n_pool*4*WARP_SIZE &&
        ggml_is_matrix(pool_mask) && pool_mask->nb[0] == sizeof(half) && pool_mask->ne[0] == n_pool && pool_mask->ne[1] == n_tokens &&
        ggml_is_matrix(m.score) && m.score->ne[1] == n_tokens && ggml_is_matrix(m.rows) && ggml_is_matrix(m.sel) && m.rows->ne[1] == n_tokens &&
        m.rows->nb[0] == sizeof(int32_t) && blocks->nb[0] == sizeof(int32_t) && blocks->ne[1] == n_pool && ggml_is_matrix(blocks) &&
        extra->nb[0] == sizeof(int32_t) && extra->ne[1] == n_tokens && ggml_is_matrix(extra) && m.rows->ne[0] >= n_top*QWEN4_INDEX_CELLS + extra->ne[0];
    const ggml_tensor * outs[] = { m.score, m.rows, m.sel };
    for (int o = 0; o < 3 && ok; ++o) {
        for (const ggml_tensor * in : { cache, pool_cell, q, pool_mask, blocks, extra }) {
            ok = ok && !ggml_cuda_tensors_overlap(outs[o], in);
        }
        for (int k = 0; k < o; ++k) {
            ok = ok && !ggml_cuda_tensors_overlap(outs[o], outs[k]);
        }
    }
    if (!ok) {
        qwen4_n_index.single++;
        return 0;
    }
    qwen4_n_index.joined++;

    qwen4_index_args a = {};
    a.keys        = (const half *) cache->data;
    a.pool_cell   = (const int32_t *) pool_cell->data;
    a.q           = (const float *) q->data;
    a.pool_mask   = (const half *) pool_mask->data;
    a.blocks      = (const int32_t *) blocks->data;
    a.extra       = (const int32_t *) extra->data;
    a.score       = (float *) m.score->data;
    a.rows        = (int32_t *) m.rows->data;
    a.sel         = (half *) m.sel->data;
    a.n_done      = counters + QWEN4_COUNTER_INDEX;
    a.s_keys      = cache->nb[1]/sizeof(half);
    a.s_q1        = q->nb[1]/sizeof(float);
    a.s_q2        = q->nb[2]/sizeof(float);
    a.s_pool_mask = pool_mask->nb[1]/sizeof(half);
    a.s_blocks    = blocks->nb[1]/sizeof(int32_t);
    a.s_extra     = extra->nb[1]/sizeof(int32_t);
    a.s_score     = m.score->nb[1]/sizeof(float);
    a.s_rows      = m.rows->nb[1]/sizeof(int32_t);
    a.s_sel       = m.sel->nb[1]/sizeof(half);
    a.n_pool      = (int) n_pool;
    a.n_top       = (int) n_top;
    a.n_res       = (int) m.rows->ne[0];
    a.n_extra     = (int) extra->ne[0];
    a.n_kv        = ggml_get_op_params_i32(m.rows, GGML_INTERNAL_OP_PARAMS + 0);
    a.weight      = ggml_get_op_params_f32(m.fill, 0);
    // ggml_cuda_op_top_k sorts up to 512 blocks, with several tokens up to 1024, with the network. The other ways take the first of equal ones.
    a.network     = n_pool <= 512 || (n_tokens > 1 && n_pool <= QWEN4_INDEX_NETWORK);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(n_pool/QWEN4_INDEX_KEYS, n_tokens), dim3(QWEN4_INDEX_THREADS), 0, ctx->stream());
    ggml_cuda_kernel_launch(qwen4_index_select, launch_params, a);
    return n;
}

static const ggml_tensor * qwen4_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// a run of jobs from node i on with views in between
struct qwen4_run {
    static constexpr int max_nodes = 64;
    int job[32];              // index of each job
    int n = 0;                // the jobs and the views of the results that only the run needs
    int     idxs[max_nodes];
    ggml_op ops[max_nodes];
};

// outs: a bit for each job whose result other nodes read
static bool qwen4_find_run(const ggml_cgraph * cgraph, const int i, const ggml_op * ops_jobs, const int n_jobs, const uint32_t outs, qwen4_run & run) {
    run.n = 0;
    int j = i;
    for (int k = 0; k < n_jobs; ++k, ++j) {
        for (; j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j]); ++j) {
            const ggml_tensor * root = qwen4_root(cgraph->nodes[j]);
            for (int l = 0; l < k; ++l) {
                if (((outs >> l) & 1) == 0 && root == cgraph->nodes[run.job[l]] && run.n < qwen4_run::max_nodes) {
                    run.idxs[run.n]  = j;
                    run.ops[run.n++] = cgraph->nodes[j]->op;
                    break;
                }
            }
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops_jobs[k] || run.n >= qwen4_run::max_nodes) {
            return false;
        }
        run.job[k]       = j;
        run.idxs[run.n]  = j;
        run.ops[run.n++] = ops_jobs[k];
    }
    return true;
}

static bool qwen4_overlap_any(const std::initializer_list<const ggml_tensor *> outs, const std::initializer_list<const ggml_tensor *> ins) {
    for (const ggml_tensor * out : outs) {
        for (const ggml_tensor * in : ins) {
            if (ggml_cuda_tensors_overlap(out, in)) {
                return true;
            }
        }
        for (const ggml_tensor * other : outs) {
            if (out != other && ggml_cuda_tensors_overlap(out, other)) {
                return true;
            }
        }
    }
    return false;
}

// F32 rows into rows of an F16 cache
static bool qwen4_is_cache_store(const ggml_tensor * t, const ggml_tensor * src, const int64_t n_cols) {
    const ggml_tensor * x = t->src[0];
    return t->op == GGML_OP_SET_ROWS && qwen4_computed(t) && qwen4_root(x) == src && x->data == src->data && qwen4_is_f32(x) && t->type == GGML_TYPE_F16 && t->nb[0] == sizeof(half) &&
        t->ne[0] == n_cols && ggml_is_matrix(t) && t->src[1]->type == GGML_TYPE_I64 && t->src[1]->nb[0] == sizeof(int64_t) && ggml_is_vector(t->src[1]);
}

// MUL_MAT(index keys) -> SET_ROWS -> MUL_MAT(values) -> MUL_MAT(keys) -> SET_ROWS(values), see qwen4_order_look
static int qwen4_try_look_in(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    static const bool off = icepick_off("look-in");
    ggml_tensor * ik = cgraph->nodes[i];
    if (off || ik->src[0]->type != GGML_TYPE_BF16 || ik->src[0]->ne[0] != QWEN4_N_EMBD || ik->src[0]->ne[1] != 4*WARP_SIZE) {
        return 0;
    }
    constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_SET_ROWS, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SET_ROWS };
    qwen4_run run;
    if (!qwen4_find_run(cgraph, i, ops, 5, 1u << 1 | 1u << 3 | 1u << 4, run)) {
        return 0;
    }
    const int outs[] = { run.job[1], run.job[3], run.job[4] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, run.idxs, run.n, run.ops, outs, 3)) {
        return 0;
    }
    ggml_tensor * ik_store = cgraph->nodes[run.job[1]];
    ggml_tensor * v        = cgraph->nodes[run.job[2]];
    ggml_tensor * k        = cgraph->nodes[run.job[3]];
    ggml_tensor * v_store  = cgraph->nodes[run.job[4]];
    const ggml_tensor * x  = ik->src[1];
    const int64_t n_tokens = x->ne[1];
    const bool groups = ggml_cuda_row_groups(n_tokens);
    if (!qwen4_tail_rows_ok(n_tokens, QWEN4_LOOK_IN_MAX_ROWS)) {
        return 0;
    }
    const int           cc      = ggml_cuda_info().devices[ctx->device].cc;
    const ggml_tensor * scratch = ggml_cuda_convert_scratch(x);
    const void *        rows    = ggml_cuda_convert_lookup(*ctx, x, GGML_TYPE_Q8_1);

    bool ok = scratch != nullptr && rows != nullptr && qwen4_is_f32(x) && ggml_is_matrix(x) && ggml_is_contiguous(x) && qwen4_is_f32(ik) && ggml_is_matrix(ik) &&
        ggml_is_matrix(ik->src[0]) && ggml_is_contiguous(ik->src[0]) && qwen4_is_weight(ik->src[0]) && ik->src[2] == nullptr &&
        (groups || ggml_cuda_should_use_mmvf(ik->src[0], GGML_TYPE_F32, GGML_TYPE_F32, cc, WARP_SIZE, n_tokens, false)) &&
        qwen4_is_cache_store(ik_store, ik, 4*WARP_SIZE) && qwen4_is_cache_store(v_store, v, QWEN4_N_FF) && ik_store->src[1]->ne[0] == n_tokens && v_store->src[1]->ne[0] == n_tokens;
    for (const ggml_tensor * mm : { v, k }) {
        const ggml_tensor * w = mm->src[0];
        ok = ok && mm->src[1] == x && mm->src[2] == nullptr && w->type == GGML_TYPE_Q8_0 && w->ne[0] == QWEN4_N_EMBD && w->ne[1] == QWEN4_N_FF && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
            qwen4_is_weight(w) && qwen4_is_f32(mm) && ggml_is_matrix(mm) && ggml_is_contiguous(mm) && !ggml_cuda_should_use_mmq_few(w, x, nullptr, mm, cc);
    }
    if (!ok || qwen4_overlap_any({ ik_store, v_store, k }, { x, scratch, ik_store->src[1], v_store->src[1] })) {
        qwen4_n_look_in.single++;
        return 0;
    }
    qwen4_n_look_in.joined++;

    qwen4_look_in_args a = {};
    a.v      = (const char *) v->src[0]->data;
    a.k      = (const char *) k->src[0]->data;
    a.ik     = (const nv_bfloat16 *) ik->src[0]->data;
    a.y      = (const block_q8_1 *) rows;
    a.x      = (const float *) x->data;
    a.s_x    = x->nb[1]/sizeof(float);
    a.v_dst  = (half *) v_store->data;
    a.v_row  = (const int64_t *) v_store->src[1]->data;
    a.s_v    = v_store->nb[1]/sizeof(half);
    a.ik_dst = (half *) ik_store->data;
    a.ik_row = (const int64_t *) ik_store->src[1]->data;
    a.s_ik   = ik_store->nb[1]/sizeof(half);
    a.k_dst  = (float *) k->data;
    a.s_k    = k->nb[1]/sizeof(float);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(QWEN4_N_FF + 4*WARP_SIZE, qwen4_n_groups(n_tokens)), dim3(QWEN4_THREADS), 0, ctx->stream());
    a.n_tokens = (int) n_tokens;
    switch (groups ? 0 : n_tokens) {
        case 0: ggml_cuda_kernel_launch(qwen4_look_in<QWEN4_GROUP, true>, launch_params, a); break;
        case 1: ggml_cuda_kernel_launch(qwen4_look_in<1>, launch_params, a); break;
        case 2: ggml_cuda_kernel_launch(qwen4_look_in<2>, launch_params, a); break;
        case 3: ggml_cuda_kernel_launch(qwen4_look_in<3>, launch_params, a); break;
        case 4: ggml_cuda_kernel_launch(qwen4_look_in<4>, launch_params, a); break;
        default: GGML_ABORT("fatal error");
    }
    return run.job[4] - i;
}

// IMROPE without YaRN, frequency factors and offset
static bool qwen4_rope_params(const ggml_tensor * rope, qwen4_rope_args & r) {
    const int32_t * op = (const int32_t *) rope->op_params;
    float freq_base;
    float ext_factor;
    memcpy(&freq_base,     op + 5, sizeof(float));
    memcpy(&r.freq_scale,  op + 6, sizeof(float));
    memcpy(&ext_factor,    op + 7, sizeof(float));
    memcpy(&r.attn_factor, op + 8, sizeof(float));
    memcpy(r.sections,     op + 11, sizeof(r.sections));
    r.n_dims      = op[1];
    r.theta_scale = powf(freq_base, -2.0f/r.n_dims);
    const int32_t n_offs = op[15];
    return op[2] == GGML_ROPE_TYPE_IMROPE && ext_factor == 0.0f && n_offs == 0 && rope->src[2] == nullptr && rope->src[1]->type == GGML_TYPE_I32 && r.n_dims == 2*WARP_SIZE;
}

// RMS_NORM -> MUL(gamma) -> ROPE
static bool qwen4_norm_rope_part(const ggml_tensor * norm, const ggml_tensor * mul, const ggml_tensor * rope, qwen4_norm_rope_args & p) {
    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * gamma = mul->src[1];
    if (mul->src[0] != norm || gamma == norm || qwen4_root(rope->src[0]) != qwen4_root(mul) || rope->src[0]->data != mul->data || !qwen4_is_f32(x) || !qwen4_is_f32(gamma) || !qwen4_is_f32(rope) ||
            x->ne[3] != 1 || (x->ne[0] != 256 && x->ne[0] != 128) || !ggml_are_same_shape(x, rope) || !ggml_is_vector(gamma) || gamma->ne[0] != x->ne[0]) {
        return false;
    }
    p.x       = (const float *) x->data;
    p.gamma   = (const float *) gamma->data;
    p.dst     = (float *) rope->data;
    p.s_x1    = x->nb[1]/sizeof(float);
    p.s_x2    = x->nb[2]/sizeof(float);
    p.s_d1    = rope->nb[1]/sizeof(float);
    p.s_d2    = rope->nb[2]/sizeof(float);
    p.eps     = ggml_get_op_params_f32(norm, 0);
    p.n_cols  = (int) x->ne[0];
    p.n_heads = (int) x->ne[1];
    p.wide    = x->ne[0] == 256 && x->ne[2] == 1; // see rms_norm_mul_rope_cuda
    return true;
}

// the pooled key of a new index block, queries, keys and queries of the index, see qwen4_order_look
static int qwen4_try_look_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    static const bool off = icepick_off("look-norm");
    const ggml_tensor * get = cgraph->nodes[i];
    if (off || get->src[0]->type != GGML_TYPE_F16 || get->ne[0] != 4*WARP_SIZE || !qwen4_is_f32(get)) {
        return 0;
    }
    constexpr ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS,
                                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_PAD, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    constexpr int n_jobs = sizeof(ops)/sizeof(ops[0]);
    qwen4_run run;
    if (!qwen4_find_run(cgraph, i, ops, n_jobs, 1u << 9 | 1u << 13 | 1u << 17 | 1u << 20, run)) {
        return 0;
    }
    const int outs[] = { run.job[9], run.job[13], run.job[17], run.job[20] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, run.idxs, run.n, run.ops, outs, 4)) {
        return 0;
    }
    ggml_tensor * nd[n_jobs];
    for (int k = 0; k < n_jobs; ++k) {
        nd[k] = cgraph->nodes[run.job[k]];
    }
    const int64_t n_tokens = nd[12]->ne[2];
    const int64_t n_new    = nd[5]->ne[1];
    if (!qwen4_tail_rows_ok(n_tokens)) {
        return 0;
    }

    // the mean of the slices of the gathered keys, as ggml_cuda_match_slice_mean
    const auto is_slice = [&](const ggml_tensor * t, const int c) {
        return qwen4_root(t) == get && qwen4_is_f32(t) && (const char *) t->data == (const char *) get->data + c*get->nb[1] && t->ne[0] == get->ne[0] && t->ne[1] == n_new && ggml_is_matrix(t) &&
            (n_new == 1 || t->nb[1] == QWEN4_INDEX_CELLS*get->nb[1]);
    };
    bool ok = get->ne[1] == QWEN4_INDEX_CELLS*n_new && ggml_is_matrix(get) && ggml_is_contiguous(get) && get->src[1]->type == GGML_TYPE_I32 && get->src[1]->nb[0] == sizeof(int32_t) &&
        ggml_is_matrix(get->src[0]) && get->src[0]->nb[0] == sizeof(half) && is_slice(nd[1]->src[0], 0) && nd[2]->src[0] == nd[1] && is_slice(nd[2]->src[1], 1) &&
        nd[3]->src[0] == nd[2] && is_slice(nd[3]->src[1], 2) && nd[4]->src[0] == nd[3] && is_slice(nd[4]->src[1], 3) && nd[5]->src[0] == nd[4] &&
        nd[6]->src[0] == nd[5] && nd[7]->src[0] == nd[6] && nd[7]->src[1] != nd[6] && qwen4_is_f32(nd[7]->src[1]) && ggml_is_vector(nd[7]->src[1]) && nd[7]->src[1]->ne[0] == 4*WARP_SIZE &&
        qwen4_root(nd[8]->src[0]) == nd[7] && nd[8]->ne[0] == 4*WARP_SIZE && nd[8]->ne[1] == 1 && nd[8]->ne[2] == n_new && qwen4_is_f32(nd[8]) &&
        qwen4_is_cache_store(nd[9], nd[8], 4*WARP_SIZE) && nd[9]->src[1]->ne[0] == n_new;

    qwen4_look_norm_args a = {};
    qwen4_rope_args ropes[4];
    ok = ok && qwen4_rope_params(nd[8], ropes[0]) && qwen4_rope_params(nd[12], ropes[1]) && qwen4_rope_params(nd[16], ropes[2]) && qwen4_rope_params(nd[20], ropes[3]) &&
        memcmp(&ropes[0], &ropes[1], sizeof(ropes[0])) == 0 && memcmp(&ropes[0], &ropes[2], sizeof(ropes[0])) == 0 && memcmp(&ropes[0], &ropes[3], sizeof(ropes[0])) == 0;
    ok = ok && qwen4_norm_rope_part(nd[10], nd[11], nd[12], a.part[0]) && qwen4_norm_rope_part(nd[14], nd[15], nd[16], a.part[1]) && qwen4_norm_rope_part(nd[18], nd[19], nd[20], a.part[2]);
    const ggml_tensor * pos = nd[12]->src[1];
    ok = ok && nd[16]->src[1] == pos && nd[20]->src[1] == pos && nd[16]->ne[2] == n_tokens && nd[20]->ne[2] == n_tokens && ggml_nelements(pos) == 4*n_tokens && ggml_nelements(nd[8]->src[1]) == 4*n_new;
    // the padding adds nothing, and the keys go into rows of the cache
    const ggml_tensor * pad = nd[13];
    ok = ok && qwen4_root(pad->src[0]) == nd[12] && pad->src[0]->data == nd[12]->data && qwen4_is_f32(pad) && ggml_are_same_shape(pad, nd[12]) && ggml_are_same_stride(pad, nd[12]);
    for (int k = 0; k < 8 && ok; ++k) {
        ok = ggml_get_op_params_i32(pad, k) == 0;
    }
    ok = ok && qwen4_is_cache_store(nd[17], nd[16], nd[16]->ne[0]*nd[16]->ne[1]) && nd[17]->src[1]->ne[0] == n_tokens && ggml_is_contiguous(nd[16]);

    ok = ok && !qwen4_overlap_any({ nd[9], pad, nd[17], nd[20] }, { nd[10]->src[0], nd[14]->src[0], nd[18]->src[0], pos, nd[8]->src[1], get->src[1], nd[9]->src[1], nd[17]->src[1] });
    // the new key goes into another part of the rows that the raw keys come from
    ok = ok && qwen4_root(nd[9]) == qwen4_root(get->src[0]) && nd[9]->nb[1] == get->src[0]->nb[1] && nd[9]->nb[1] == 2*4*WARP_SIZE*sizeof(half) &&
        (const char *) nd[9]->data == (const char *) get->src[0]->data + 4*WARP_SIZE*sizeof(half);
    if (!ok) {
        qwen4_n_look_norm.single++;
        return 0;
    }
    qwen4_n_look_norm.joined++;

    a.rope              = ropes[0];
    a.pos               = (const int32_t *) pos->data;
    a.n_tokens          = (int) n_tokens;
    a.part[0].dst       = (float *) pad->data;
    a.part[1].dst_half  = (half *) nd[17]->data;
    a.part[1].dst_row   = (const int64_t *) nd[17]->src[1]->data;
    a.part[1].s_d2      = nd[17]->nb[1]/sizeof(half);
    a.ik                = (const half *) get->src[0]->data;
    a.ik_cell           = (const int32_t *) get->src[1]->data;
    a.new_pos           = (const int32_t *) nd[8]->src[1]->data;
    a.gamma             = (const float *) nd[7]->src[1]->data;
    a.pooled            = (half *) nd[9]->data;
    a.pooled_row        = (const int64_t *) nd[9]->src[1]->data;
    a.s_ik              = get->src[0]->nb[1]/sizeof(half);
    a.s_pooled          = nd[9]->nb[1]/sizeof(half);
    a.scale             = ggml_get_op_params_f32(nd[5], 0);
    a.bias              = ggml_get_op_params_f32(nd[5], 1);
    a.eps               = ggml_get_op_params_f32(nd[6], 0);
    a.n_new             = (int) n_new;
    const int n_blocks = (a.part[0].n_heads + a.part[1].n_heads + a.part[2].n_heads)*a.n_tokens + a.n_new;
    ggml_cuda_kernel_launch(qwen4_look_norm, ggml_cuda_kernel_launch_params(dim3(n_blocks), dim3(QWEN4_NORM_ROPE_THREADS), 0, ctx->stream()), a);
    return run.job[n_jobs - 1] - i;
}

// Puts the jobs of a look-back layer from the matmul of the index keys at i on in the order that the two kernels above need:
// small matmuls and their stores, the matmul of the queries, the one of the index queries, all norms and rotations.
// The same order for every batch size, see ggml_cuda_gather_ssm_conv_state. Changes nothing if a node would come before its inputs.
static void qwen4_order_look(ggml_cgraph * cgraph, const int i, ggml_backend_graph_optimize_params * params) {
    const ggml_tensor * ik = cgraph->nodes[i];
    if (ik->op != GGML_OP_MUL_MAT || ik->src[0]->type != GGML_TYPE_BF16 || ik->src[0]->ne[0] != QWEN4_N_EMBD || ik->src[0]->ne[1] != 4*WARP_SIZE || !ggml_is_matrix(ik->src[0])) {
        return;
    }
    // up to the gather of the pooled keys that the scores read
    constexpr int max_nodes = 96;
    int end = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + max_nodes && end < 0; ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_GET_ROWS) {
            continue;
        }
        for (int k = j + 1; k < cgraph->n_nodes && k < j + 8; ++k) {
            if (cgraph->nodes[k]->op == GGML_OP_LIGHTNING_INDEXER && qwen4_root(cgraph->nodes[k]->src[1]) == cgraph->nodes[j]) {
                end = j;
            }
        }
    }
    if (end < 0) {
        return;
    }
    const int n = end - i;
    ggml_tensor ** nd = cgraph->nodes + i;
    const auto find = [&](const ggml_tensor * t) {
        for (int k = 0; k < n; ++k) {
            if (nd[k] == t) {
                return k;
            }
        }
        return -1;
    };

    int stage[max_nodes];
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * t = nd[k];
        stage[k] = 3;
        if (t->op == GGML_OP_MUL_MAT) {
            stage[k] = t->src[0]->ne[1] > 2*QWEN4_N_FF ? 1 : t->src[0]->type == GGML_TYPE_BF16 && t->src[0]->ne[1] == QWEN4_N_FF ? 2 : 0;
        } else if (t->op == GGML_OP_SET_ROWS && qwen4_root(t->src[0])->op == GGML_OP_MUL_MAT) {
            stage[k] = 0;
        }
    }
    // a view goes with its first user
    for (int k = n - 1; k >= 0; --k) {
        if (!ggml_cuda_is_view_or_noop(nd[k])) {
            continue;
        }
        for (int u = k + 1; u < n; ++u) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nd[u]->src[s] == nd[k]) {
                    stage[k] = std::min(stage[k], stage[u]);
                }
            }
        }
    }
    int order[max_nodes];
    int at[max_nodes];
    int m = 0;
    for (int st = 0; st < 4; ++st) {
        for (int k = 0; k < n; ++k) {
            if (stage[k] == st) {
                at[k]      = m;
                order[m++] = k;
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int s = -1; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = s < 0 ? nd[k]->view_src : nd[k]->src[s];
            const int           p   = src ? find(src) : -1;
            if (p >= 0 && at[p] > at[k]) {
                return;
            }
        }
        // what reads or writes the same cache keeps its order
        if (nd[k]->op != GGML_OP_SET_ROWS) {
            continue;
        }
        const ggml_tensor * cache = qwen4_root(nd[k]);
        for (int o = 0; o < n; ++o) {
            bool uses = false;
            if (o != k && !ggml_cuda_is_view_or_noop(nd[o])) {
                uses = qwen4_root(nd[o]) == cache;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    uses = uses || (nd[o]->src[s] && qwen4_root(nd[o]->src[s]) == cache);
                }
            }
            if (uses && (o < k) != (at[o] < at[k])) {
                return;
            }
        }
    }
    std::vector<ggml_tensor *> sorted(n);
    for (int k = 0; k < n; ++k) {
        sorted[k] = nd[order[k]];
    }
    std::copy(sorted.begin(), sorted.end(), nd);

    // no result of the last job gets the memory of its inputs
    ggml_tensor * last = nullptr;
    for (int k = n - 1; k >= 0 && last == nullptr; --k) {
        last = ggml_cuda_is_view_or_noop(nd[k]) ? nullptr : nd[k];
    }
    for (int k = 0; k < n && last != nullptr; ++k) {
        if (nd[k]->op == GGML_OP_MUL_MAT && nd[k] != last) {
            params->add_alloc_dep(params->user_data, nd[k], last);
        }
        if (nd[k]->op == GGML_OP_ROPE || nd[k]->op == GGML_OP_SET_ROWS || nd[k]->op == GGML_OP_GET_ROWS) {
            params->add_alloc_dep(params->user_data, nd[k]->src[1], last);
        }
    }
}

static std::atomic<bool> qwen4_tail_off{false};

void ggml_cuda_qwen4_tail_set_off(const bool off) {
    qwen4_tail_off = off;
}

int ggml_cuda_try_fuse_qwen4_tail(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    if (qwen4_tail_off || !qwen4_tail_device_ok(ctx)) {
        return 0;
    }
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_GET_ROWS: {
            for (const auto fuse : { qwen4_try_memory_in, qwen4_try_index, qwen4_try_look_norm }) {
                if (const int n = fuse(ctx, cgraph, i)) {
                    return n;
                }
            }
            return 0;
        }
        case GGML_OP_MUL:      return qwen4_try_ffn_tail(ctx, cgraph, i);
        case GGML_OP_MUL_MAT: {
            const int n = qwen4_try_router(ctx, cgraph, i);
            return n > 0 ? n : qwen4_try_look_in(ctx, cgraph, i);
        }
        default:               return 0;
    }
}

void ggml_cuda_qwen4_tail_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (qwen4_tail_off) {
        return;
    }
    static const bool memory_in_off = icepick_off("memory-in");
    static const bool look_off      = icepick_off("look-in") && icepick_off("look-norm");
    for (int i = 0; i < cgraph->n_nodes && !look_off; ++i) {
        qwen4_order_look(cgraph, i, params);
    }
    const ggml_tensor * conv = nullptr; // the last SSM_CONV
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_SSM_CONV) {
            conv = node;
        }
        // the inputs of the convolution must stay until the matmul behind it, whose result could get their memory
        if (!memory_in_off && conv != nullptr && qwen4_is_beta_alpha(node)) {
            const ggml_tensor * cat = conv->src[0];
            while (cat != nullptr && (cat->op == GGML_OP_CONT || cat->op == GGML_OP_TRANSPOSE)) {
                cat = cat->src[0];
            }
            if (cat != nullptr && cat->op == GGML_OP_CONCAT && cat->src[0]->op == GGML_OP_GET_ROWS) {
                params->add_alloc_dep(params->user_data, cat->src[1], node);
                params->add_alloc_dep(params->user_data, cat->src[0]->src[1], node);
            }
            conv = nullptr;
        }
        // the end of the expert block reads the experts and their weights in its last job. Only for the rows that it takes: with 5
        // rows the longer lifetimes alone cost 0.7 us per layer on an RTX 5090.
        qwen4_ffn_tail_match m;
        if (node->op == GGML_OP_MUL && qwen4_match_ffn_tail(cgraph, i, m) && qwen4_tail_rows_ok(m.add->ne[1], QWEN4_FFN_MAX_ROWS)) {
            for (const ggml_tensor * t : { m.moe.experts, m.moe.weights, (const ggml_tensor *) m.glu, (const ggml_tensor *) m.share }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), m.add);
            }
        }
        qwen4_router_match r;
        if (node->op == GGML_OP_MUL_MAT && qwen4_match_router(cgraph, i, r)) {
            params->add_alloc_dep(params->user_data, node->src[1], r.weights);
            qwen4_make_counters(ctx);
        }
        qwen4_index_match x;
        if (node->op == GGML_OP_GET_ROWS && qwen4_match_index(cgraph, i, x)) {
            for (ggml_tensor * t : { node->src[0], node->src[1], x.score->src[0], x.score->src[3], x.score, x.rows->src[2], x.rows->src[3] }) {
                params->add_alloc_dep(params->user_data, t, x.last);
            }
            qwen4_make_counters(ctx);
        }
    }
}
