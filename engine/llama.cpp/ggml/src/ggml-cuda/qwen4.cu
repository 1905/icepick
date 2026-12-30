#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "quantize-warp.cuh"
#include "qwen4.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include "../ggml-icepick.h"

#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <string>

static constexpr int QWEN4_HC       = 4;   // streams
static constexpr int QWEN4_N_LO     = 256; // values of the low-rank part
static constexpr int QWEN4_MAX_ROWS = 5;   // tokens

static constexpr int QWEN4_DOWN_WARPS   = 4;   // the default layout of mul_mat_vec_q for 1 to 4 tokens
static constexpr int QWEN4_FEW_ROWS     = 4;   // of the matrix in a block, for 5 tokens
static constexpr int QWEN4_NORM_THREADS = 512; // 4 values each, the threads of rms_norm_f32 for a group of 2048 values

// the input rows of qwen4_hc_down_few: 8192 values of 8 bits, then a float scale for each 32 of them. As large as q8_1 rows.
static constexpr int       QWEN4_FEW_TOKENS   = 5;
static constexpr int       QWEN4_FEW_NE       = 4*QWEN4_HC*QWEN4_NORM_THREADS;
static constexpr int       QWEN4_FEW_ROW_SIZE = QWEN4_FEW_NE + QWEN4_FEW_NE/QK8_1*sizeof(float);
static constexpr ggml_type QWEN4_FEW_TYPE     = GGML_TYPE_I8; // marks them in the convert scratch, no other kernel asks for this type
static_assert(QWEN4_FEW_ROW_SIZE == QWEN4_FEW_NE/QK8_1*sizeof(block_q8_1), "the rows must fit into the convert scratch");

// the matmul order of 32 lanes: warp_reduce_sum adds lane i and i ^ 16, then i ^ 8, ... The explicit roundings keep the
// product of a lane apart from the sum, as in the lanes. All lanes get the same value, so one thread can add them up.
static __device__ __forceinline__ float qwen4_sum_lanes(float (&a)[32]) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < offset; ++i) {
            a[i] = __fadd_rn(a[i], a[i + offset]);
        }
    }
    return a[0];
}

// one row of the up matrix in registers, and its product with the q8_1 values of a token
template <ggml_type type> struct qwen4_up_row;

template <> struct qwen4_up_row<GGML_TYPE_Q8_0> {
    static constexpr int n16 = 17; // 8 blocks of 34 bytes

    int   v[64];
    float d[8];

    // the values of the even blocks start in the middle of an int
    __device__ __forceinline__ void load(const int4 * s) {
        int w[4*n16];
#pragma unroll
        for (int k = 0; k < n16; ++k) {
            const int4 t = s[k];
            w[4*k + 0] = t.x;
            w[4*k + 1] = t.y;
            w[4*k + 2] = t.z;
            w[4*k + 3] = t.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            d[2*j + 0] = __half2float(__ushort_as_half((unsigned short) (w[17*j + 0] & 0xffff)));
            d[2*j + 1] = __half2float(__ushort_as_half((unsigned short) ((unsigned) w[17*j + 8] >> 16)));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[16*j + 0 + i] = (int) __funnelshift_r((unsigned) w[17*j + i], (unsigned) w[17*j + i + 1], 16);
                v[16*j + 8 + i] = w[17*j + 9 + i];
            }
        }
    }

    // the float operations of vec_dot_q8_0_q8_1 for the 32 lanes of a warp, lane i has the values 8*i to 8*i + 7
    __device__ __forceinline__ float dot(const int4 * q, const float * dq) const {
        int u[64];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int4 t = q[k];
            u[4*k + 0] = t.x;
            u[4*k + 1] = t.y;
            u[4*k + 2] = t.z;
            u[4*k + 3] = t.w;
        }
        float a[32];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float dd = d[b]*dq[b];
#pragma unroll
            for (int i = 4*b; i < 4*b + 4; ++i) {
                const int sumi = ggml_cuda_dp4a(v[2*i + 1], u[2*i + 1], ggml_cuda_dp4a(v[2*i], u[2*i], 0));
                a[i] = __fmul_rn(dd, (float) sumi);
            }
        }
        return qwen4_sum_lanes(a);
    }
};

template <> struct qwen4_up_row<GGML_TYPE_Q5_K> {
    static constexpr int n16 = 11; // one block of 176 bytes

    const int4 * row;

    __device__ __forceinline__ void load(const int4 * s) { row = s; }

    // the lanes 16 to 31 of the matmul have no block, they add zeros
    __device__ __forceinline__ float dot(const int4 * q, const float * dq) const {
        const int * u = (const int *) q;
        float a[32] = { 0.0f };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int offset = 2*(i/4);
            const int iq     = i % 4;
            mmvq_kq_row<GGML_TYPE_Q5_K> r;
            mmvq_kq_col                 c;
            mmvq_kq_load_row<GGML_TYPE_Q5_K>(r, row, 0, 2*i);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                c.u[2*j + 0] = u[8*(offset + j) + iq + 0];
                c.u[2*j + 1] = u[8*(offset + j) + iq + 4];
                c.d8[j]      = dq[offset + j];
            }
            a[i] = mmvq_kq_dot<GGML_TYPE_Q5_K>(r, c, 2*i);
        }
        return qwen4_sum_lanes(a);
    }
};

// The down matmul of a mixer: Q8_0 rows of 8192 values, for the row counts of mul_mat_vec_q. Same threads and same order of
// the sums as its layout for these rows, but the weights are loaded into registers before the job in front has ended.
// n_rows_block: 2 as in mul_mat_vec_q, or 4 for fewer blocks that each read all of y. The sums of a row stay the same.
// groups: see ggml_cuda_row_groups, blockIdx.y is the group of n_tokens tokens. The places behind the last token n_all repeat it and are not written.
template <int n_tokens, int n_rows_block, bool groups>
static __device__ __forceinline__ void qwen4_hc_down_impl(const char * down, const block_q8_1 * y, float * dst, const int n_rows, const int64_t s_dst, const int n_all) {
    constexpr int n_iters = 8; // each reads 32 blocks of a row, a thread has 8 values of one block

    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int row0 = n_rows_block*blockIdx.x;
    const int kqs  = 2*(tid % 4);
    const int t0   = groups ? blockIdx.y*n_tokens : 0;
    const int nt   = groups ? min(n_tokens, n_all - t0) : n_tokens;

    mmvq_q8_row w[n_iters][n_rows_block];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int i = 0; i < n_rows_block; ++i) {
            mmvq_q8_load_row(w[k][i], down, (row0 + i)*32*n_iters + 32*k + tid/4, kqs);
        }
    }

    // the next job can start and request its weights
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    mmvq_q8_col c[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
            mmvq_q8_load_col(c[k][j], y + ((t0 + (groups ? min(j, nt - 1) : j))*n_iters + k)*32 + tid/4, kqs);
        }
    }

    float tmp[n_tokens][n_rows_block] = {{0.0f}};
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
            for (int i = 0; i < n_rows_block; ++i) {
                tmp[j][i] += mmvq_q8_dot(w[k][i], c[k][j]);
            }
        }
    }

    __shared__ float s_tmp[QWEN4_DOWN_WARPS - 1][n_tokens][n_rows_block][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
            for (int i = 0; i < n_rows_block; ++i) {
                s_tmp[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

#pragma unroll
    for (int j = 0; j < n_tokens; ++j) {
#pragma unroll
        for (int i = 0; i < n_rows_block; ++i) {
#pragma unroll
            for (int l = 0; l < QWEN4_DOWN_WARPS - 1; ++l) {
                tmp[j][i] += s_tmp[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum(tmp[j][i]);
            if (threadIdx.x == (unsigned) i && row0 + i < n_rows && (!groups || j < nt)) {
                dst[(t0 + j)*s_dst + row0 + i] = tmp[j][i];
            }
        }
    }
}

template <int n_tokens, int n_rows_block>
__launch_bounds__(QWEN4_DOWN_WARPS*WARP_SIZE, 1)
static __global__ void qwen4_hc_down(const char * down, const block_q8_1 * y, float * dst, const int n_rows, const int64_t s_dst) {
    qwen4_hc_down_impl<n_tokens, n_rows_block, false>(down, y, dst, n_rows, s_dst, n_tokens);
}

__launch_bounds__(QWEN4_DOWN_WARPS*WARP_SIZE, 1)
static __global__ void qwen4_hc_down_groups(const char * down, const block_q8_1 * y, float * dst, const int n_rows, const int64_t s_dst, const int n_all) {
    qwen4_hc_down_impl<GGML_CUDA_GROUP_ROWS, 4, true>(down, y, dst, n_rows, s_dst, n_all);
}

// The down matmul for 5 tokens, which mul_mat_q_few does today: its sums and its input, but 65 blocks in place of 17 and
// no conversion job. mul_mat_q_few adds up the 256 blocks of a row in 4 chains, one for each warp: chain w has the blocks
// 64*i + 16*w to 64*i + 16*w + 15 for i = 0 to 3, one after the other. Here each thread has the integer products of 2 blocks,
// then one thread adds up a chain.
template <int n_tokens>
__launch_bounds__(QWEN4_DOWN_WARPS*WARP_SIZE, 1)
static __global__ void qwen4_hc_down_few(const char * down, const char * y, float * dst, const int64_t s_dst, const float zero) {
    constexpr int n_threads = QWEN4_DOWN_WARPS*WARP_SIZE;
    constexpr int n_blocks  = QWEN4_FEW_NE/QK8_1;
    constexpr int n_iters   = n_blocks/n_threads;
    constexpr int n_rows    = QWEN4_FEW_ROWS;
    constexpr int n_chains  = 4;
    static_assert(n_rows*n_tokens*n_chains <= n_threads, "a thread adds up one chain");

    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int row0 = n_rows*blockIdx.x;

    __shared__ float4 s_prod[n_rows][n_tokens][n_blocks/4];
    __shared__ float4 s_dy[n_tokens][n_blocks/4];
    __shared__ float  s_sum[n_rows][n_tokens][n_chains];

    // A q8_0 block has 34 bytes: a half scale and 32 values. The odd blocks start in the middle of an int, their values do not.
    const bool odd = tid % 2 != 0;
    int w[n_iters][n_rows][9];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
            const int * src = (const int *) (down + ((row0 + i)*n_blocks + k*n_threads + tid)*(int) sizeof(block_q8_0) - (odd ? 2 : 0));
#pragma unroll
            for (int l = 0; l < 9; ++l) {
                w[k][i][l] = src[l];
            }
        }
    }

    // the next job can start and request its weights
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    int4  q[n_iters][n_tokens][2];
    float d[n_iters][n_tokens];
#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            const char * row = y + t*QWEN4_FEW_ROW_SIZE;
            const int    b   = k*n_threads + tid;
            q[k][t][0] = ((const int4 *) row)[2*b + 0];
            q[k][t][1] = ((const int4 *) row)[2*b + 1];
            d[k][t]    = ((const float *) (row + QWEN4_FEW_NE))[b];
        }
    }

#pragma unroll
    for (int k = 0; k < n_iters; ++k) {
        const int b = k*n_threads + tid;
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            ((float *) s_dy[t])[b] = d[k][t];
        }
#pragma unroll
        for (int i = 0; i < n_rows; ++i) {
            const int (&wi)[9] = w[k][i];
            const float dx = __half2float(__ushort_as_half((unsigned short) (odd ? (unsigned) wi[0] >> 16 : wi[0] & 0xffff)));
            int v[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                v[l] = odd ? wi[l + 1] : (int) __funnelshift_r((unsigned) wi[l], (unsigned) wi[l + 1], 16);
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const int4 q0 = q[k][t][0];
                const int4 q1 = q[k][t][1];
                int sumi = ggml_cuda_dp4a(v[0], q0.x, 0);
                sumi = ggml_cuda_dp4a(v[1], q0.y, sumi);
                sumi = ggml_cuda_dp4a(v[2], q0.z, sumi);
                sumi = ggml_cuda_dp4a(v[3], q0.w, sumi);
                sumi = ggml_cuda_dp4a(v[4], q1.x, sumi);
                sumi = ggml_cuda_dp4a(v[5], q1.y, sumi);
                sumi = ggml_cuda_dp4a(v[6], q1.z, sumi);
                sumi = ggml_cuda_dp4a(v[7], q1.w, sumi);
                ((float *) s_prod[i][t])[b] = __fmul_rn((float) sumi, dx);
            }
        }
    }
    __syncthreads();

    if (tid < n_rows*n_tokens*n_chains) {
        const int i = tid/(n_tokens*n_chains);
        const int t = tid/n_chains % n_tokens;
        const int c = tid % n_chains;
        float sum = zero; // not a constant, as in qwen4_hc_up_mix
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float4 p  = s_prod[i][t][16*l + 4*c + m];
                const float4 dy = s_dy[t][16*l + 4*c + m];
                sum = fmaf(dy.x, p.x, sum);
                sum = fmaf(dy.y, p.y, sum);
                sum = fmaf(dy.z, p.z, sum);
                sum = fmaf(dy.w, p.w, sum);
            }
        }
        s_sum[i][t][c] = sum;
    }
    __syncthreads();

    if (tid < n_rows*n_tokens) {
        const int i = tid / n_tokens;
        const int t = tid % n_tokens;
        float sum = s_sum[i][t][0];
#pragma unroll
        for (int c = 1; c < n_chains; ++c) {
            sum = __fadd_rn(sum, s_sum[i][t][c]);
        }
        dst[t*s_dst + row0 + i] = sum;
    }
}

// The second half of a mixer in one job:
//     lo    = scale_lo*down + bias_lo                  written to lo_dst by the first block, other nodes read it too
//     gate  = up * silu(the first 256 values of lo)    as mul_mat_vec_q with q8_1 values
//     dst   = scale*sum over the streams of x*sigmoid(gate), also as q8_1 rows
// A block computes 32 values of dst, the q8_1 block of the next matmul. They need 32 rows of the up matrix for each stream:
// warp s reads the rows of stream s, all rows of all blocks at once, before the job in front has ended. Each thread then
// has one row and adds up its product alone. The q8_1 values of lo are few, so every block computes them for itself.
template <ggml_type type>
__launch_bounds__(QWEN4_HC*WARP_SIZE, 1)
static __global__ void qwen4_hc_up_mix(
        const char * up, const float * down, float * lo_dst, const float * x, float * dst, block_q8_1 * rows,
        const int n_embd, const int n_down, const int n_tokens, const int tokens_per_block,
        const int64_t s_down, const int64_t s_lo, const int64_t s_x1, const int64_t s_x2, const int64_t s_dst,
        const float scale_lo, const float bias_lo, const float scale, const float zero, const bool up_is_weight) {
    typedef qwen4_up_row<type> row_t;
    constexpr int n16 = row_t::n16;

    const int lane = threadIdx.x;
    const int ih   = threadIdx.y;
    const int i0   = 32*blockIdx.x + lane;
    const int t0   = blockIdx.y*tokens_per_block;
    const int nt   = min(tokens_per_block, n_tokens - t0);

    __shared__ int4   s_up[QWEN4_HC][WARP_SIZE*n16];
    __shared__ int4   s_q[QWEN4_MAX_ROWS][QWEN4_N_LO/16];
    __shared__ float  s_d[QWEN4_MAX_ROWS][QWEN4_N_LO/32];
    __shared__ float2 s_mix[QWEN4_MAX_ROWS][QWEN4_HC][WARP_SIZE];

    // only weights, which no job writes, are read before the wait
    if (!up_is_weight) {
        ggml_cuda_pdl_sync();
    }

    row_t row;
    {
        const int4 * src = (const int4 *) up + (int64_t) (ih*n_embd + 32*blockIdx.x)*n16;
        int4 w[n16];
#pragma unroll
        for (int k = 0; k < n16; ++k) {
            w[k] = src[k*WARP_SIZE + lane];
        }
#pragma unroll
        for (int k = 0; k < n16; ++k) {
            s_up[ih][k*WARP_SIZE + lane] = w[k];
        }
        __syncwarp();
        row.load(&s_up[ih][lane*n16]);
    }

    // the next job can start and request its weights
    ggml_cuda_pdl_lc();

    if (up_is_weight) {
        ggml_cuda_pdl_sync();
    }

    // each warp has 32 consecutive values, two times
    const int tid = ih*WARP_SIZE + lane;
    float v[QWEN4_MAX_ROWS][2];
    float xv[QWEN4_MAX_ROWS];
#pragma unroll
    for (int t = 0; t < QWEN4_MAX_ROWS; ++t) {
        if (t < nt) {
            v[t][0] = down[(t0 + t)*s_down + tid];
            v[t][1] = down[(t0 + t)*s_down + tid + QWEN4_N_LO/2];
            xv[t]   = x[(t0 + t)*s_x2 + ih*s_x1 + i0];
        }
    }
#pragma unroll
    for (int t = 0; t < QWEN4_MAX_ROWS; ++t) {
        if (t < nt) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int   i  = tid + k*QWEN4_N_LO/2;
                const float lo = scale_lo * v[t][k] + bias_lo;
                if (blockIdx.x == 0 && lo_dst != nullptr) {
                    lo_dst[(t0 + t)*s_lo + i] = lo;
                }

                // same arithmetic as ggml_cuda_store_q8_1, the matmul only needs d
                const float xi   = ggml_cuda_op_silu_single(lo);
                const float amax = warp_reduce_max<QK8_1>(fabsf(xi));

                const float  d = amax / 127.0f;
                const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

                ((int8_t *) s_q[t])[i] = q;
                if (lane == 0) {
                    s_d[t][i/QK8_1] = __half2float(__float2half_rn(d));
                }
            }
        }
    }
    if (blockIdx.x == 0 && lo_dst != nullptr) {
        for (int i = QWEN4_N_LO + tid; i < n_down; i += QWEN4_HC*WARP_SIZE) {
            for (int t = t0; t < t0 + nt; ++t) {
                lo_dst[t*s_lo + i] = scale_lo * down[t*s_down + i] + bias_lo;
            }
        }
    }
    __syncthreads();

    for (int t = 0; t < nt; ++t) {
        const float gate = row.dot(s_q[t], s_d[t]);
        s_mix[t][ih][lane] = make_float2(t == 0 ? xv[0] : t == 1 ? xv[1] : t == 2 ? xv[2] : t == 3 ? xv[3] : xv[4], 1.0f / (1.0f + expf(-gate)));
    }
    __syncthreads();

    // the sum over the streams, one token per warp
    for (int t = ih; t < nt; t += QWEN4_HC) {
        float sum = zero; // not a constant: the compiler would drop it, and a sum of -0 would stay -0
#pragma unroll
        for (int s = 0; s < QWEN4_HC; ++s) {
            const float2 m = s_mix[t][s][lane];
            sum = fmaf(m.x, m.y, sum);
        }
        const float res = scale * sum;
        dst[(t0 + t)*s_dst + i0] = res;
        if (rows != nullptr) {
            ggml_cuda_store_q8_1(rows + (int64_t) (t0 + t)*(n_embd/QK8_1) + blockIdx.x, lane, res);
        }
    }
}

// The residual update of the block in front and the first part of a mixer in one job:
//     p        = scale_out*sigmoid(scale_in*post)          the weight of the block output for each stream
//     residual = x*p + residual                            as dsv4_hc_post
//     dst      = rms_norm(residual)*gamma                  as rms_norm_f32 with 512 threads, also as q8_1 rows
// few: the rows for qwen4_hc_down_few in place of q8_1, with the arithmetic of quantize_mmq_few_q8_1.
// A block computes one stream of one token, the group of the norm.
__launch_bounds__(QWEN4_NORM_THREADS, 1)
static __global__ void qwen4_hc_post_norm(
        const float * x, const float * residual, const float * post, const float * gamma, float * dst_residual, float * dst, block_q8_1 * rows,
        const int n_embd, const int64_t s_x, const int64_t s_r1, const int64_t s_r2, const int64_t s_post, const int64_t s_gamma,
        const int64_t s_dr1, const int64_t s_dr2, const int64_t s_d1, const int64_t s_d2,
        const float scale_in, const float scale_out, const float eps, const bool few) {
    ggml_cuda_pdl_lc();

    const int tid = threadIdx.x;
    const int ih  = blockIdx.x;
    const int it  = blockIdx.y;

    __shared__ float s_sum[32];

    ggml_cuda_pdl_sync();

    const float4 xs = ((const float4 *) (x        + it*s_x))[tid];
    const float4 rs = ((const float4 *) (residual + it*s_r2 + ih*s_r1))[tid];
    const float4 m  = ((const float4 *) (gamma    + ih*s_gamma))[tid];

    float p = post[it*s_post + ih];
    p = scale_out * (1.0f / (1.0f + expf(-(scale_in * p))));

    const float4 v = make_float4(fmaf(xs.x, p, rs.x), fmaf(xs.y, p, rs.y), fmaf(xs.z, p, rs.z), fmaf(xs.w, p, rs.w));
    ((float4 *) (dst_residual + it*s_dr2 + ih*s_dr1))[tid] = v;

    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = block_reduce<block_reduce_method::SUM, QWEN4_NORM_THREADS>(tmp, s_sum);
    // explicit rounding as in rms_norm_mul_sigmoid_f32, and n_embd is an argument for the same division as in rms_norm_f32
    const float scale = rsqrtf(__fadd_rn(tmp / n_embd, eps));

    float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;
    ((float4 *) (dst + it*s_d2 + ih*s_d1))[tid] = r;

    if (rows != nullptr) {
        // one q8_1 block = 8 float4 on 8 consecutive lanes, as in rms_norm_f32
        float amax = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
        amax = warp_reduce_max<8>(amax);

        if (few) {
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            char4 q;
            q.x = roundf(r.x*d_inv);
            q.y = roundf(r.y*d_inv);
            q.z = roundf(r.z*d_inv);
            q.w = roundf(r.w*d_inv);

            char * row = (char *) rows + it*QWEN4_FEW_ROW_SIZE;
            ((char4 *) row)[ih*QWEN4_NORM_THREADS + tid] = q;
            if (tid % 8 == 0) {
                ((float *) (row + QWEN4_FEW_NE))[(ih*QWEN4_NORM_THREADS + tid)/8] = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            }
            return;
        }

        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(r.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : roundf(r.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(r.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : roundf(r.w / d);

        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

        block_q8_1 * b = rows + (int64_t) (it*QWEN4_HC + ih)*(n_embd/QK8_1) + tid/8;
        char4 qv;
        qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
        ((char4 *) b->qs)[tid % 8] = qv;
        if (tid % 8 == 0) {
            b->ds = make_half2(d, d * sum);
        }
    }
}

// ---- the nodes

static bool qwen4_off(const char * name) {
    return icepick_off("mixer") || icepick_off(name);
}

// A layout with the same bits that is off unless the environment variable ICEPICK_ON lists it:
// mixer-split: 2 in place of 5 tokens in a block of the second half. On an RTX 5090 faster alone with 5 tokens, slower between large matmuls.
static bool qwen4_on(const char * name) {
    return icepick_on(name);
}

static bool qwen4_is_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

// joined: launched or captured as one job. single: the nodes match, but the memory does not allow it. More than 5 rows do not count.
struct qwen4_count {
    std::atomic<int64_t> joined{0};
    std::atomic<int64_t> single{0};
};
static qwen4_count qwen4_n_in;
static qwen4_count qwen4_n_down;
static qwen4_count qwen4_n_up;

void ggml_cuda_qwen4_log_counts() {
    if (qwen4_n_in.joined + qwen4_n_in.single + qwen4_n_down.joined + qwen4_n_up.joined + qwen4_n_up.single > 0) {
        GGML_LOG_INFO("icepick: mixer jobs launched or captured: mixer-in %" PRId64 " joined, %" PRId64 " single; mixer-down %" PRId64 "; mixer-up %" PRId64 " joined, %" PRId64 " single\n",
                qwen4_n_in.joined.load(), qwen4_n_in.single.load(), qwen4_n_down.joined.load(), qwen4_n_up.joined.load(), qwen4_n_up.single.load());
    }
}

// written for Blackwell, see icepick-cards.cuh for Ampere and Ada
static bool qwen4_device_ok(const ggml_backend_cuda_context * ctx) {
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN && cc != GGML_CUDA_CC_GB10) || ggml_cuda_icepick_ampere_ada(cc);
}

// a tensor that no job writes: its data can be read before the job in front has ended
static bool qwen4_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

// SCALE -> [VIEW of the first 256 columns ->] SILU -> MUL_MAT(up) -> RESHAPE -> DSV4_HC_PRE (gated)
struct qwen4_up_mix_match {
    ggml_tensor * scale;
    ggml_tensor * up;
    ggml_tensor * pre;
    bool          write_scale; // other nodes read the scaled rows too
};

// returns the number of nodes after the SCALE, or 0; only checks that do not depend on the number of tokens
static int qwen4_match_up_mix(const ggml_cgraph * cgraph, const int i, qwen4_up_mix_match & m) {
    static const bool off = qwen4_off("mixer-up");
    if (off || i + 5 > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_SCALE) {
        return 0;
    }
    const int n = cgraph->nodes[i + 1]->op == GGML_OP_VIEW ? 5 : 4;
    if (i + n >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_op with_view[] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const ggml_op no_view[]   = { GGML_OP_SCALE,               GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const int     idxs[]      = { i, i + 1, i + 2, i + 3, i + 4, i + 5 };
    const int     outs[]      = { i + n, i };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n + 1, n == 5 ? with_view : no_view, outs, n == 5 ? 2 : 1)) {
        return 0;
    }
    ggml_tensor * scale = cgraph->nodes[i];
    ggml_tensor * silu  = cgraph->nodes[i + n - 3];
    ggml_tensor * up    = cgraph->nodes[i + n - 2];
    ggml_tensor * gate  = cgraph->nodes[i + n - 1];
    ggml_tensor * pre   = cgraph->nodes[i + n];

    const ggml_tensor * lo   = silu->src[0];
    const ggml_tensor * down = scale->src[0];
    const ggml_tensor * w    = up->src[0];
    const ggml_tensor * x    = pre->src[0];

    const bool lo_ok = n == 5 ? lo == cgraph->nodes[i + 1] && lo->src[0] == scale && lo->view_offs == scale->view_offs && lo->nb[1] == scale->nb[1] : lo == scale;
    if (!lo_ok || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || up->src[1] != silu || gate->src[0] != up ||
            pre->src[1] != gate || ggml_get_op_params_i32(pre, 1) == 0) {
        return 0;
    }
    for (const ggml_tensor * t : { down, (const ggml_tensor *) scale, lo, (const ggml_tensor *) silu, (const ggml_tensor *) up, (const ggml_tensor *) gate, x, (const ggml_tensor *) pre }) {
        if (!qwen4_is_f32(t)) {
            return 0;
        }
    }
    const int64_t n_embd = pre->ne[0];
    if ((w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_Q5_K) || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || w->ne[0] != QWEN4_N_LO ||
            w->ne[1] != n_embd*QWEN4_HC || n_embd % MATRIX_ROW_PADDING != 0 || n_embd > 65536) {
        return 0;
    }
    if (!ggml_is_matrix(down) || !ggml_are_same_shape(down, scale) || lo->ne[0] != QWEN4_N_LO || !ggml_is_contiguous(silu) || !ggml_is_contiguous(up) ||
            !ggml_is_contiguous(gate) || gate->ne[0] != n_embd || gate->ne[1] != QWEN4_HC || x->ne[0] != n_embd || x->ne[1] != QWEN4_HC || x->ne[3] != 1 || !ggml_is_matrix(pre)) {
        return 0;
    }

    m = { scale, up, pre, n == 5 };
    return n;
}

static int qwen4_try_up_mix(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    qwen4_up_mix_match m;
    const int n = qwen4_match_up_mix(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * down     = m.scale->src[0];
    const ggml_tensor * w        = m.up->src[0];
    const ggml_tensor * x        = m.pre->src[0];
    const int64_t       n_embd   = m.pre->ne[0];
    const int64_t       n_tokens = m.pre->ne[1];

    // not for a mixer in Q5_K: its single matmuls take other kernels, with other sums
    const bool groups = ggml_cuda_row_groups(n_tokens) && m.up->src[0]->type == GGML_TYPE_Q8_0;
    if (n_tokens > QWEN4_MAX_ROWS && !groups) {
        return 0;
    }
    // all blocks read down and x while others write
    const ggml_tensor * scratch   = ggml_cuda_convert_scratch(m.pre);
    const auto          conflicts = [&](const ggml_tensor * out) { return ggml_cuda_tensors_overlap(out, down) || ggml_cuda_tensors_overlap(out, x); };
    if (!ggml_cuda_is_aligned(w, 16) || conflicts(m.pre) || (scratch != nullptr && conflicts(scratch)) ||
            (m.write_scale && (conflicts(m.scale) || ggml_cuda_tensors_overlap(m.scale, m.pre) || (scratch != nullptr && ggml_cuda_tensors_overlap(m.scale, scratch))))) {
        qwen4_n_up.single++;
        return 0;
    }
    qwen4_n_up.joined++;

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the matmuls behind the mixer
    int64_t      stride_row = 0;
    block_q8_1 * rows       = ggml_cuda_convert_dst_q8_1(*ctx, m.pre, stride_row);
    if (stride_row*QK8_1 != n_embd) {
        rows = nullptr;
    }

    static const bool split = qwen4_on("mixer-split");
    const int  tokens_per_block = split ? 2 : groups ? GGML_CUDA_GROUP_ROWS : QWEN4_MAX_ROWS;
    const dim3 grid(n_embd/32, (n_tokens + tokens_per_block - 1)/tokens_per_block);
    const dim3 block(WARP_SIZE, QWEN4_HC);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid, block, 0, ctx->stream());
    ggml_cuda_kernel_launch(w->type == GGML_TYPE_Q8_0 ? qwen4_hc_up_mix<GGML_TYPE_Q8_0> : qwen4_hc_up_mix<GGML_TYPE_Q5_K>, launch_params,
            (const char *) w->data, (const float *) down->data, m.write_scale ? (float *) m.scale->data : nullptr, (const float *) x->data,
            (float *) m.pre->data, rows, (int) n_embd, (int) down->ne[0], (int) n_tokens, tokens_per_block,
            (int64_t) (down->nb[1]/sizeof(float)), (int64_t) (m.scale->nb[1]/sizeof(float)), (int64_t) (x->nb[1]/sizeof(float)),
            (int64_t) (x->nb[2]/sizeof(float)), (int64_t) (m.pre->nb[1]/sizeof(float)),
            ggml_get_op_params_f32(m.scale, 0), ggml_get_op_params_f32(m.scale, 1), ggml_get_op_params_f32(m.pre, 0), 0.0f, qwen4_is_weight(w));

    if (rows != nullptr) {
        ctx->convert_scratch_set(ggml_cuda_convert_scratch(m.pre), ggml_nrows(m.pre), GGML_TYPE_Q8_1);
    }
    return n;
}

// the Q8_0 down matrix of a mixer, whose kernels here load it before they wait
static bool qwen4_down_ok(const ggml_tensor * w, const int64_t n_tokens) {
    static const bool off = qwen4_off("mixer-down");
    return !off && w->type == GGML_TYPE_Q8_0 && w->ne[0] == QWEN4_FEW_NE && w->ne[1] <= 512 && w->ne[1] % QWEN4_FEW_ROWS == 0 && ggml_is_matrix(w) &&
        ggml_is_contiguous(w) && ggml_cuda_is_aligned(w, 4) && qwen4_is_weight(w) && (n_tokens <= QWEN4_FEW_TOKENS || ggml_cuda_row_groups(n_tokens));
}

// SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL(gamma)
struct qwen4_post_norm_match {
    ggml_tensor * sigmoid;
    ggml_tensor * scale;
    ggml_tensor * post;
    ggml_tensor * norm;
    ggml_tensor * mul;
};

// returns the number of nodes after the SIGMOID, or 0
static int qwen4_match_post_norm(const ggml_cgraph * cgraph, const int i, qwen4_post_norm_match & m) {
    static const bool off = qwen4_off("mixer-in");
    if (off || i + 4 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_UNARY || cgraph->nodes[i + 2]->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }
    const ggml_op ops[]  = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int     idxs[] = { i, i + 1, i + 2, i + 3, i + 4 };
    const int     outs[] = { i + 2, i + 4 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, outs, 2)) {
        return 0;
    }
    m = { cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], cgraph->nodes[i + 4] };

    const ggml_tensor * x        = m.post->src[0];
    const ggml_tensor * residual = m.post->src[1];
    const ggml_tensor * weights  = m.sigmoid->src[0];
    const ggml_tensor * gamma    = m.mul->src[1];
    if (ggml_get_unary_op(m.sigmoid) != GGML_UNARY_OP_SIGMOID || m.scale->src[0] != m.sigmoid || ggml_get_op_params_f32(m.scale, 1) != 0.0f ||
            m.post->src[2] != m.scale || m.post->src[3] != nullptr || m.norm->src[0] != m.post || m.mul->src[0] != m.norm || gamma == m.norm) {
        return 0;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    for (const ggml_tensor * t : { x, residual, weights, gamma, (const ggml_tensor *) m.sigmoid, (const ggml_tensor *) m.scale, (const ggml_tensor *) m.post, (const ggml_tensor *) m.mul }) {
        if (!qwen4_is_f32(t) || t->ne[3] != 1) {
            return 0;
        }
    }
    // the norm of other row lengths adds up the squares in another order
    if (n_embd != 4*QWEN4_NORM_THREADS || (n_tokens > QWEN4_MAX_ROWS && !ggml_cuda_row_groups(n_tokens)) || !ggml_is_matrix(x) || !ggml_is_matrix(weights) || weights->ne[0] != QWEN4_HC || weights->ne[1] != n_tokens ||
            residual->ne[0] != n_embd || residual->ne[1] != QWEN4_HC || residual->ne[2] != n_tokens || !ggml_are_same_shape(residual, m.post) || !ggml_are_same_shape(residual, m.mul) ||
            !ggml_is_matrix(gamma) || gamma->ne[0] != n_embd || gamma->ne[1] != QWEN4_HC || !ggml_is_contiguous(m.mul)) {
        return 0;
    }
    return 4;
}

static int qwen4_try_post_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    qwen4_post_norm_match m;
    const int n = qwen4_match_post_norm(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * x        = m.post->src[0];
    const ggml_tensor * residual = m.post->src[1];
    const ggml_tensor * weights  = m.sigmoid->src[0];
    const ggml_tensor * gamma    = m.mul->src[1];
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(m.mul);
    const int64_t       n_embd   = x->ne[0];

    // the blocks of one stream read x while others write
    bool ok = !ggml_cuda_tensors_overlap(m.post, m.mul);
    for (const ggml_tensor * t : { x, residual, gamma, (const ggml_tensor *) m.post, (const ggml_tensor *) m.mul }) {
        ok = ok && ggml_cuda_is_aligned(t, 16);
    }
    for (const ggml_tensor * out : { (const ggml_tensor *) m.post, (const ggml_tensor *) m.mul, scratch }) {
        for (const ggml_tensor * in : { x, residual, weights, gamma }) {
            ok = ok && (out == nullptr || !ggml_cuda_tensors_overlap(out, in));
        }
    }
    if (!ok) {
        qwen4_n_in.single++;
        return 0;
    }
    qwen4_n_in.joined++;

    // [TAG_CONVERT_SCRATCH] also write the q8_1 rows for the down matmul
    int64_t      stride_row = 0;
    block_q8_1 * rows       = ggml_cuda_convert_dst_q8_1(*ctx, m.mul, stride_row);
    if (stride_row*QK8_1 != n_embd) {
        rows = nullptr;
    }

    // for 5 tokens the matmul behind the norm reads other rows
    bool few = false;
    for (int j = i + n + 1; j < cgraph->n_nodes && j <= i + n + 4 && x->ne[1] == QWEN4_FEW_TOKENS; ++j) {
        const ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1]->view_src == m.mul) {
            few = qwen4_down_ok(mm->src[0], x->ne[1]) && !ggml_cuda_row_groups(x->ne[1]);
            break;
        }
    }

    const auto stride = [](const ggml_tensor * t, const int dim) { return (int64_t) (t->nb[dim]/sizeof(float)); };
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(QWEN4_HC, x->ne[1]), dim3(QWEN4_NORM_THREADS), 0, ctx->stream());
    ggml_cuda_kernel_launch(qwen4_hc_post_norm, launch_params,
            (const float *) x->data, (const float *) residual->data, (const float *) weights->data, (const float *) gamma->data,
            (float *) m.post->data, (float *) m.mul->data, rows, (int) n_embd,
            stride(x, 1), stride(residual, 1), stride(residual, 2), stride(weights, 1), stride(gamma, 1),
            stride(m.post, 1), stride(m.post, 2), stride(m.mul, 1), stride(m.mul, 2),
            1.0f, ggml_get_op_params_f32(m.scale, 0), ggml_get_op_params_f32(m.norm, 0), few);

    if (rows != nullptr) {
        ctx->convert_scratch_set(ggml_cuda_convert_scratch(m.mul), ggml_nrows(m.mul), few ? QWEN4_FEW_TYPE : GGML_TYPE_Q8_1);
    }
    return n;
}

bool ggml_cuda_qwen4_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t n_tokens = src1->ne[1];
    if (!qwen4_down_ok(src0, n_tokens) || !ggml_is_matrix(src1) || !ggml_is_matrix(dst) || !qwen4_is_f32(dst) || !qwen4_device_ok(&ctx)) {
        return false;
    }
    // with one token mul_mat_vec_q has one row per block, which does not change the sums
    const bool   groups = ggml_cuda_row_groups(n_tokens);
    const bool   few    = n_tokens == QWEN4_FEW_TOKENS && !groups;
    const void * rows = ggml_cuda_convert_lookup(ctx, src1, few ? QWEN4_FEW_TYPE : GGML_TYPE_Q8_1);
    if (rows == nullptr) {
        return false;
    }
    qwen4_n_down.joined++;

    // 4 in place of 2 rows of the matrix in a block, same bits. RTX 5090, one mixer with 3 tokens: 5.72 against 6.03 us, 11.08 without own kernels
    static const bool tall = !qwen4_off("mixer-tall");
    const auto launch = [&](auto kernel) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(src0->ne[1]/(tall ? 4 : 2)), dim3(WARP_SIZE, QWEN4_DOWN_WARPS), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, launch_params, (const char *) src0->data, (const block_q8_1 *) rows, (float *) dst->data, (int) src0->ne[1], (int64_t) (dst->nb[1]/sizeof(float)));
    };
    if (groups) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(src0->ne[1]/4, (n_tokens + GGML_CUDA_GROUP_ROWS - 1)/GGML_CUDA_GROUP_ROWS), dim3(WARP_SIZE, QWEN4_DOWN_WARPS), 0, ctx.stream());
        ggml_cuda_kernel_launch(qwen4_hc_down_groups, launch_params, (const char *) src0->data, (const block_q8_1 *) rows, (float *) dst->data, (int) src0->ne[1], (int64_t) (dst->nb[1]/sizeof(float)), (int) n_tokens);
        return true;
    }
    switch (n_tokens) {
        case 1: launch(tall ? qwen4_hc_down<1, 4> : qwen4_hc_down<1, 2>); break;
        case 2: launch(tall ? qwen4_hc_down<2, 4> : qwen4_hc_down<2, 2>); break;
        case 3: launch(tall ? qwen4_hc_down<3, 4> : qwen4_hc_down<3, 2>); break;
        case 4: launch(tall ? qwen4_hc_down<4, 4> : qwen4_hc_down<4, 2>); break;
        case QWEN4_FEW_TOKENS: {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(dim3(src0->ne[1]/QWEN4_FEW_ROWS), dim3(WARP_SIZE, QWEN4_DOWN_WARPS), 0, ctx.stream());
            ggml_cuda_kernel_launch(qwen4_hc_down_few<QWEN4_FEW_TOKENS>, launch_params, (const char *) src0->data, (const char *) rows, (float *) dst->data, (int64_t) (dst->nb[1]/sizeof(float)), 0.0f);
        } break;
        default: GGML_ABORT("fatal error");
    }
    return true;
}

int ggml_cuda_try_fuse_qwen4(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    if (!qwen4_device_ok(ctx)) {
        return 0;
    }
    const int n = qwen4_try_up_mix(ctx, cgraph, i);
    return n > 0 ? n : qwen4_try_post_norm(ctx, cgraph, i);
}

void ggml_cuda_qwen4_add_alloc_deps(ggml_cgraph * cgraph, const int i, ggml_backend_graph_optimize_params * params) {
    qwen4_up_mix_match up_mix;
    if (qwen4_match_up_mix(cgraph, i, up_mix)) {
        params->add_alloc_dep(params->user_data, up_mix.scale->src[0], up_mix.pre);
    }
    // only for the few rows that the kernel takes: for a large batch this would hold two more residuals
    qwen4_post_norm_match post_norm;
    if (qwen4_match_post_norm(cgraph, i, post_norm)) {
        for (ggml_tensor * t : { post_norm.post->src[0], post_norm.post->src[1], post_norm.sigmoid->src[0] }) {
            params->add_alloc_dep(params->user_data, t, post_norm.mul);
        }
    }
}
