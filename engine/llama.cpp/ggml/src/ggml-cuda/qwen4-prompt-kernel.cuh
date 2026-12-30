#pragma once

// The device code of qwen4-prompt.cu, a header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq-ring-kernel.cuh"
#include "mmq-flow-kernel.cuh"
#include "quantize-types.cuh"
#include "round-fast.cuh"

using namespace ggml_cuda_mma;

// A mixer reads the four streams of the residual (33 MB for 1,024 tokens) and writes their mean. As single jobs it also writes
// the normed streams and the gate, 33 MB each, for the next job to read. Here:
//   qwen4_prompt_norm   residual update of the block in front, norm, rows for the down matmul. Keeps one factor per stream
//   qwen4_prompt_down   the down matmul, in parts
//   qwen4_prompt_lo     the sum of the parts, scale, SiLU, rows for the up matmul
//   qwen4_prompt_mix    up matmul, gate, mean over the normed streams (residual * factor * gamma), rows for the next matmuls

static constexpr int QWEN4_P_HC           = 4;    // streams
static constexpr int QWEN4_P_EMBD         = 2048; // values of a stream
static constexpr int QWEN4_P_LO           = 256;  // values of the low-rank part
static constexpr int QWEN4_P_NORM_THREADS = QWEN4_P_EMBD/4;
static constexpr int QWEN4_P_MIX_VALUES   = 32;   // of the mean, one block of an int8 row. They need 32 rows of the up matrix for each stream
static constexpr int QWEN4_P_MIX_COLS     = 32;   // tokens per step
static constexpr int QWEN4_P_ROW_BYTES    = QWEN4_P_LO/QK8_0*sizeof(block_q8_0);

static_assert(QWEN4_P_ROW_BYTES == QWEN4_P_LO + 16, "a row in shared memory has the size of a row in the file");

// 4 values of a row of block_q8_1_mmq, with the arithmetic of quantize_mmq_q8_1. 8 lanes that follow each other hold 32 values.
// All lanes of a warp must call it, only those with write store their values
static __device__ __forceinline__ void qwen4_prompt_store_rows(block_q8_1_mmq * y, const int iqs, const float4 xi, const bool round_fast, const bool write) {
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    if (round_fast) {
        q.x = ggml_cuda_round_i8(xi.x*d_inv);
        q.y = ggml_cuda_round_i8(xi.y*d_inv);
        q.z = ggml_cuda_round_i8(xi.z*d_inv);
        q.w = ggml_cuda_round_i8(xi.w*d_inv);
    } else {
        q.x = roundf(xi.x*d_inv);
        q.y = roundf(xi.y*d_inv);
        q.z = roundf(xi.z*d_inv);
        q.w = roundf(xi.w*d_inv);
    }
    const float d = 1.0f / d_inv;

    if (write) {
        ((char4 *) y->qs)[iqs/4] = q;
        if (iqs % 32 == 0) {
            y->d4[iqs/32] = d;
        }
    }
}

// has_post: first p = scale_out*sigmoid(scale_in*post) and residual = x*p + residual, as dsv4_hc_post. dst_residual may be residual
// then the norm of rms_norm_f32 with 512 threads and the product with gamma.
// A block goes through every gridDim.x-th token with all four streams: it reads x once and gamma once, and it asks for the next token
// before it computes the current one
template <bool has_post>
__launch_bounds__(QWEN4_P_NORM_THREADS, 1)
static __global__ void qwen4_prompt_norm(
        const float * x, const float * residual, const float * post, const float * gamma, float * dst_residual, float * factors, block_q8_1_mmq * rows,
        const int n_embd, const int n_tokens, const int64_t s_x, const int64_t s_r1, const int64_t s_r2, const int64_t s_post, const int64_t s_gamma,
        const int64_t s_dr1, const int64_t s_dr2, const float scale_in, const float scale_out, const float eps, const bool round_fast,
        const char * w_down, const char * w_up, const int nbytes_down, const int nbytes_up) {
    ggml_cuda_pdl_lc();
    constexpr int HC     = QWEN4_P_HC;
    constexpr int nwarps = QWEN4_P_NORM_THREADS/WARP_SIZE;

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    extern __shared__ float4 data_qwen4_prompt[];
    float * s_sum = (float *) data_qwen4_prompt; // [HC][nwarps]

    // the next jobs find their matrices in L2, 4 MB together. 0 bytes: no prefetch
#pragma unroll 1
    for (int line = blockIdx.x*QWEN4_P_NORM_THREADS + tid; line < (nbytes_down + nbytes_up)/128; line += gridDim.x*QWEN4_P_NORM_THREADS) {
        ggml_cuda_prefetch_l2(line < nbytes_down/128 ? w_down + int64_t(line)*128 : w_up + int64_t(line - nbytes_down/128)*128);
    }

    ggml_cuda_pdl_sync();

    float4 m[HC];
#pragma unroll
    for (int ih = 0; ih < HC; ++ih) {
        m[ih] = ((const float4 *) (gamma + ih*s_gamma))[tid];
    }

    float4 x_next;
    float  p_next[HC];
    float4 v_next[HC];
    const auto load = [&](const int it) {
        if constexpr (has_post) {
            x_next = ((const float4 *) (x + it*s_x))[tid];
        }
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            if constexpr (has_post) {
                p_next[ih] = post[it*s_post + ih];
            }
            v_next[ih] = ((const float4 *) (residual + it*s_r2 + ih*s_r1))[tid];
        }
    };

    int it = blockIdx.x;
    if (it >= n_tokens) {
        return;
    }
    load(it);
    while (true) {
        const float4 xs = x_next;
        float4 v  [HC];
        float  p  [HC];
        float  sum[HC];
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            v[ih] = v_next[ih];
            p[ih] = p_next[ih];
        }
        const int next = it + gridDim.x;
        if (next < n_tokens) {
            load(next);
        }

#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            float4 & r = v[ih];
            if constexpr (has_post) {
                const float w = scale_out * (1.0f / (1.0f + expf(-(scale_in * p[ih]))));
                r = make_float4(fmaf(xs.x, w, r.x), fmaf(xs.y, w, r.y), fmaf(xs.z, w, r.z), fmaf(xs.w, w, r.w));
                ((float4 *) (dst_residual + it*s_dr2 + ih*s_dr1))[tid] = r;
            }
            // as block_reduce for 512 threads: the sum of a warp, then the sum over the warps
            float tmp = 0.0f;
            tmp += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
            tmp = warp_reduce_sum(tmp);
            if (lane == 0) {
                s_sum[ih*nwarps + warp] = tmp;
            }
        }
        __syncthreads();
#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            sum[ih] = warp_reduce_sum(lane < nwarps ? s_sum[ih*nwarps + lane] : 0.0f);
        }
        __syncthreads(); // the next token overwrites the sums

#pragma unroll
        for (int ih = 0; ih < HC; ++ih) {
            // explicit rounding and n_embd as an argument for the same bits as in rms_norm_f32, see qwen4_hc_post_norm
            const float scale = rsqrtf(__fadd_rn(sum[ih] / n_embd, eps));
            if (tid == 0) {
                factors[it*HC + ih] = scale;
            }
            float4 r = make_float4(scale*v[ih].x, scale*v[ih].y, scale*v[ih].z, scale*v[ih].w);
            r.x *= m[ih].x;
            r.y *= m[ih].y;
            r.z *= m[ih].z;
            r.w *= m[ih].w;

            const int i = ih*QWEN4_P_EMBD + 4*tid;
            qwen4_prompt_store_rows(rows + int64_t(i/QK8_1_MMQ)*n_tokens + it, i % QK8_1_MMQ, r, round_fast, true);
        }
        if (next >= n_tokens) {
            break;
        }
        it = next;
    }
}

// has_post: first p = scale_out*sigmoid(scale_in*post) and residual = x*p + residual, as dsv4_hc_post. dst_residual may be residual
// then the norm of rms_norm_f32 with 512 threads and the product with gamma. A block computes one stream of one token
// Measured on an RTX 5090. qwen4_prompt_norm replaces it, ICEPICK_OFF=norm-by-token brings it back
template <bool has_post>
__launch_bounds__(QWEN4_P_NORM_THREADS, 1)
static __global__ void qwen4_prompt_norm_lane(
        const float * x, const float * residual, const float * post, const float * gamma, float * dst_residual, float * factors, block_q8_1_mmq * rows,
        const int n_embd, const int n_tokens, const int64_t s_x, const int64_t s_r1, const int64_t s_r2, const int64_t s_post, const int64_t s_gamma,
        const int64_t s_dr1, const int64_t s_dr2, const float scale_in, const float scale_out, const float eps, const bool round_fast,
        const char * w_down, const char * w_up, const int nbytes_down, const int nbytes_up) {
    ggml_cuda_pdl_lc();

    const int tid = threadIdx.x;
    const int ih  = blockIdx.x;
    const int it  = blockIdx.y;

    extern __shared__ float4 data_qwen4_prompt[];
    float * s_sum = (float *) data_qwen4_prompt; // 32

    // the next jobs find their matrices in L2, 4 MB together. 0 bytes: no prefetch
    const int line = (it*QWEN4_P_HC + ih)*QWEN4_P_NORM_THREADS + tid;
    if (line < nbytes_down/128) {
        ggml_cuda_prefetch_l2(w_down + int64_t(line)*128);
    } else if (line - nbytes_down/128 < nbytes_up/128) {
        ggml_cuda_prefetch_l2(w_up + int64_t(line - nbytes_down/128)*128);
    }

    ggml_cuda_pdl_sync();

    const float4 m = ((const float4 *) (gamma    + ih*s_gamma))[tid];
    float4       v = ((const float4 *) (residual + it*s_r2 + ih*s_r1))[tid];
    if constexpr (has_post) {
        const float4 xs = ((const float4 *) (x + it*s_x))[tid];
        float p = post[it*s_post + ih];
        p = scale_out * (1.0f / (1.0f + expf(-(scale_in * p))));
        v = make_float4(fmaf(xs.x, p, v.x), fmaf(xs.y, p, v.y), fmaf(xs.z, p, v.z), fmaf(xs.w, p, v.w));
        ((float4 *) (dst_residual + it*s_dr2 + ih*s_dr1))[tid] = v;
    }

    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = block_reduce<block_reduce_method::SUM, QWEN4_P_NORM_THREADS>(tmp, s_sum);
    // explicit rounding and n_embd as an argument for the same bits as in rms_norm_f32, see qwen4_hc_post_norm
    const float scale = rsqrtf(__fadd_rn(tmp / n_embd, eps));
    if (tid == 0) {
        factors[it*QWEN4_P_HC + ih] = scale;
    }

    float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;

    const int i = ih*QWEN4_P_EMBD + 4*tid;
    qwen4_prompt_store_rows(rows + int64_t(i/QK8_1_MMQ)*n_tokens + it, i % QK8_1_MMQ, r, round_fast, true);
}

// The down matmul of 260 rows with 8,192 values. mul_mat_q has one block per SM. It works on tiles of 128 x 128 and cuts their k into
// 170 parts, and a third of its blocks has a tile with only 4 rows. Here the parts between the same cuts are computed by smaller tiles, two
// blocks per SM, the ones with 4 rows last. Each part has its sums in memory, qwen4_prompt_lo adds them in the order of mul_mat_q.
static constexpr int QWEN4_P_DOWN_TILE      = 64; // rows and columns
static constexpr int QWEN4_P_DOWN_MAX_TILES = 64; // of mul_mat_q

struct qwen4_prompt_parts {
    float  * data;   // [n_rows, n_tokens, parts]
    int      ntj;    // columns of tiles of mul_mat_q
    int      ntiles;
    uint32_t mask [QWEN4_P_DOWN_MAX_TILES]; // see mmq_ring_split
    int      first[QWEN4_P_DOWN_MAX_TILES]; // the first block of a tile
};

struct qwen4_prompt_down_params {
    const char           * x;
    const block_q8_1_mmq * y;
    int     n_rows;
    int     n_tokens;
    int     nstages; // of 128 values
    int64_t row_bytes;
    qwen4_prompt_parts parts;
};

static __host__ __device__ __forceinline__ int qwen4_prompt_down_tiles(const int n, const int size = QWEN4_P_DOWN_TILE) {
    return (n + size - 1)/size;
}
static constexpr int QWEN4_P_DOWN_MID = 80; // columns of a tile for 65 to 80 tokens

// flow: the sums of the tensor cores are floats and the copies have fewer addresses to compute, see mmq-flow-kernel.cuh. With tiles of 64 it brings
// nothing: the mixer is as fast as before on the RTX 5090, and 2048 x 64 2.6 % slower
template <bool flow, int J>
static __device__ __forceinline__ void qwen4_prompt_down_impl(const qwen4_prompt_down_params & p) {
#ifdef CP_ASYNC_AVAILABLE
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int I       = QWEN4_P_DOWN_TILE;
    constexpr int cols_w  = J/4; // columns that a warp copies, flow
    constexpr int NJ      = J/2/tile_C::J; // tiles of 8 columns per warp
    constexpr int nblocks = QK8_1_MMQ/QK8_0;
    constexpr int nbytes_stage = (I + J)*MMQ_RING_STRIDE;
    constexpr int ncopies      = (I + J)*MMQ_RING_NCHUNKS;

    extern __shared__ float4 data_qwen4_prompt[];
    char * shared = (char *) data_qwen4_prompt; // two stages, see mul_mat_q8_0_ring

    // the tile of mul_mat_q, then the part and the place in it
    int t = p.parts.ntiles - 1;
    while (p.parts.first[t] > int(blockIdx.x)) {
        --t;
    }
    const int ti = t / p.parts.ntj;
    const int tj = t % p.parts.ntj;
    const int ni = qwen4_prompt_down_tiles(min(MMQ_RING_TILE, p.n_rows   - ti*MMQ_RING_TILE));
    const int nj = qwen4_prompt_down_tiles(min(MMQ_RING_TILE, p.n_tokens - tj*MMQ_RING_TILE), J);
    const int place = (blockIdx.x - p.parts.first[t]) % (ni*nj);
    const int part  = (blockIdx.x - p.parts.first[t]) / (ni*nj);
    const int row0  = ti*MMQ_RING_TILE + place/nj*I;
    const int col0  = tj*MMQ_RING_TILE + place%nj*J;
    const int row1  = min(row0 + I, p.n_rows);
    const int col1  = min(col0 + J, p.n_tokens);

    uint32_t cuts = p.parts.mask[t]; // where the parts behind the first one start
    int step0 = 0;
#pragma unroll 1
    for (int s = 0; s < part; ++s) {
        step0 = __ffs(cuts) - 1;
        cuts &= cuts - 1;
    }
    const int stage0 = step0*MMQ_RING_STAGES_ITER;
    const int stage1 = cuts != 0 ? (__ffs(cuts) - 1)*MMQ_RING_STAGES_ITER : p.nstages;

    ggml_cuda_pdl_sync();

    const int tid    = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int i_warp = (threadIdx.y / 2)*tile_C::I;
    const int j_warp = (threadIdx.y % 2)*NJ*tile_C::J;
    const bool active = row0 + i_warp < row1 && col0 + j_warp < col1;

    // flow: warps 0 to 3 copy 16 rows each, 8 lanes the first 8 pieces of a row and then a lane the last one, warps 4 to 7 copy columns
    const int          w4      = threadIdx.y % 4;
    const int          lane    = threadIdx.x;
    const unsigned int shared0 = ggml_cuda_cvta_generic_to_shared(shared);
    const int64_t      off_x   = (row0 + 16*w4 + lane/8)*p.row_bytes + 16*(lane % 8);
    const int64_t      off_x8  = (row0 + 16*w4 + lane  )*p.row_bytes + 16*8;
    const int          rows_w  = row1 - row0 - 16*w4; // that this warp has to copy
    const int          chunks  = (col1 - col0)*MMQ_RING_NCHUNKS - cols_w*w4*MMQ_RING_NCHUNKS;

    const auto load_stage_flow = [&](const int buf, const int stage) {
        const unsigned int dst = shared0 + buf*nbytes_stage;
        if (threadIdx.y < 4) {
            const char * x = p.x + int64_t(stage)*(nblocks*sizeof(block_q8_0)) - (stage % 2)*8;
            const char * s = x + off_x;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (4*k + lane/8 < rows_w) {
                    cp_async_cg_16<0>(dst + (16*w4 + 4*k + lane/8)*MMQ_RING_STRIDE + 16*(lane % 8), s);
                }
                s += 4*p.row_bytes;
            }
            if (lane < 16 && lane < rows_w) {
                cp_async_cg_16<0>(dst + (16*w4 + lane)*MMQ_RING_STRIDE + 16*8, x + off_x8);
            }
        } else {
            const char * y = (const char *) (p.y + int64_t(stage)*p.n_tokens + col0 + cols_w*w4) + 16*lane;
#pragma unroll
            for (int l = 0; l < cols_w*MMQ_RING_NCHUNKS; l += WARP_SIZE) {
                if (l + lane < min(chunks, cols_w*MMQ_RING_NCHUNKS)) {
                    cp_async_cg_16<0>(dst + (I + cols_w*w4)*MMQ_RING_STRIDE + 16*(l + lane), y + 16*l);
                }
            }
        }
    };

    const auto load_stage_ring = [&](const int buf, const int stage) {
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(shared + buf*nbytes_stage);
        const char * x = p.x + int64_t(stage)*(nblocks*sizeof(block_q8_0)) - (stage % 2)*8;
        const char * y = (const char *) (p.y + int64_t(stage)*p.n_tokens + col0);
#pragma unroll
        for (int l0 = 0; l0 < ncopies; l0 += 256) {
            const int l  = l0 + tid;
            const int ly = l - I*MMQ_RING_NCHUNKS;
            if (ly < 0) {
                const int row = row0 + l/MMQ_RING_NCHUNKS;
                if (row < row1) {
                    cp_async_cg_16<0>(dst + 16*l, x + row*p.row_bytes + 16*(l % MMQ_RING_NCHUNKS));
                }
            } else if (l < ncopies && col0 + ly/MMQ_RING_NCHUNKS < col1) {
                cp_async_cg_16<0>(dst + 16*l, y + 16*ly);
            }
        }
    };

    const auto load_stage = [&](const int buf, const int stage) {
        if constexpr (flow) {
            load_stage_flow(buf, stage);
        } else {
            load_stage_ring(buf, stage);
        }
    };
    const int bias = (int) __float_as_uint(MMQ_FLOW_BIAS);

    float sum[NJ][tile_C::ne] = {{0.0f}};
    load_stage(0, stage0);
    cp_async_commit_group();
    int buf = 0;
    for (int stage = stage0; ; ++stage, buf ^= 1) {
        const bool has_next = stage + 1 < stage1;
        if (has_next) {
            load_stage(buf ^ 1, stage + 1);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();

        if (active) {
            const char * xs = shared + buf*nbytes_stage + (i_warp + threadIdx.x/4)*MMQ_RING_STRIDE + (stage % 2)*8;
            const char * ys = shared + buf*nbytes_stage + (I + j_warp)*MMQ_RING_STRIDE;
            tile_A A [nblocks];
            float  dA[nblocks][2];
#pragma unroll
            for (int b = 0; b < nblocks; ++b) {
                mmq_ring_load_a(A[b], dA[b], xs, xs + 8*MMQ_RING_STRIDE, b);
            }
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
                const int   * y_qs = (const int   *) (ys + jn*tile_C::J*MMQ_RING_STRIDE) + 4;
                const float * y_df = (const float *) (ys + jn*tile_C::J*MMQ_RING_STRIDE);
#pragma unroll
                for (int b = 0; b < nblocks; ++b) {
                    tile_B B;
                    load_generic(B, y_qs + b*QI8_1, MMQ_RING_STRIDE/int(sizeof(int)));
                    float dB[2];
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        dB[l] = y_df[tile_C::get_j(l)*(MMQ_RING_STRIDE/int(sizeof(float))) + b];
                    }
                    tile_C C;
                    if constexpr (flow) {
                        mmq_flow_mma(C, A[b], B, bias);
                    } else {
                        mma(C, A[b], B);
                    }
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        if constexpr (flow) {
                            sum[jn][l] += fmaf(mmq_flow_as_float(C.x[l]), dA[b][l/2], -MMQ_FLOW_BIAS*dA[b][l/2])*dB[l%2];
                        } else {
                            sum[jn][l] += C.x[l]*dA[b][l/2]*dB[l%2]; // as in ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma
                        }
                    }
                }
            }
        }
        if (!has_next) {
            break;
        }
        __syncthreads(); // the next copies overwrite this stage
    }

    if (active) {
#pragma unroll
        for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int i = row0 + i_warp + tile_C::get_i(l);
                const int j = col0 + j_warp + jn*tile_C::J + tile_C::get_j(l);
                if (i < row1 && j < col1) {
                    p.parts.data[(int64_t(part)*p.n_tokens + j)*p.n_rows + i] = sum[jn][l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(p);
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

__launch_bounds__(256, 2)
static __global__ void qwen4_prompt_down(const qwen4_prompt_down_params p) {
    qwen4_prompt_down_impl<false, QWEN4_P_DOWN_TILE>(p);
}

__launch_bounds__(256, 2)
static __global__ void qwen4_prompt_down_mid(const qwen4_prompt_down_params p) {
    qwen4_prompt_down_impl<true, QWEN4_P_DOWN_MID>(p);
}

// the values 4*k to 4*k + 3 of token it: the last part, and to it the sum of the others from the last one to the first one, see mmq-ring-split.h
// ahead: 8 parts are asked for at once, not each one after the sum of the one before it. The same sums in the same order
template <bool ahead>
static __device__ __forceinline__ float4 qwen4_prompt_sum_parts(const qwen4_prompt_parts & parts, const int n_rows, const int n_tokens, const int it, const int k) {
    const uint32_t mask   = parts.mask[4*k/MMQ_RING_TILE*parts.ntj + it/MMQ_RING_TILE];
    const float4 * values = (const float4 *) (parts.data + int64_t(it)*n_rows) + k;
    const int64_t  stride = int64_t(n_tokens)*n_rows/4;
    const int      last   = __popc(mask);
    const auto     add    = [](const float4 a, const float4 b) { return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)); };
    float4 v = values[last*stride];
    if (last > 0) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        constexpr int n_ahead = ahead ? 8 : 1;
#pragma unroll 1
        for (int s = last - 1; s >= 0; s -= n_ahead) {
            float4 w[n_ahead];
#pragma unroll
            for (int l = 0; l < n_ahead; ++l) {
                w[l] = values[max(s - l, 0)*stride];
            }
#pragma unroll
            for (int l = 0; l < n_ahead; ++l) {
                if (s - l >= 0) {
                    acc = add(acc, w[l]);
                }
            }
        }
        v = add(v, acc);
    }
    return v;
}

// the sum of the parts alone, for the small matrices that no mixer reads. log2_rows: of n_rows
template <bool ahead>
static __global__ void qwen4_prompt_add_parts(const qwen4_prompt_parts parts, float * dst, const int n_rows, const int log2_rows, const int n_tokens, const int64_t s_dst) {
    ggml_cuda_pdl_lc();
    const unsigned int i = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i >= (unsigned int) n_rows*n_tokens) {
        return;
    }
    ggml_cuda_pdl_sync();
    const int it  = i >> log2_rows;
    const int row = i & (n_rows - 1);
    *(float4 *) (dst + it*s_dst + row) = qwen4_prompt_sum_parts<ahead>(parts, n_rows, n_tokens, it, row/4);
}

struct qwen4_prompt_lo_params {
    const float    * down; // or nullptr: the sum of the parts
    float          * lo;
    block_q8_1_mmq * rows;
    int     n_down;
    int     n_tokens;
    int64_t s_down;
    int64_t s_lo;
    float   scale;
    float   bias;
    bool    round_fast;
    qwen4_prompt_parts parts;
};

// lo = scale*down + bias for all n_down values, SiLU of the first 256 of them as rows for the up matmul. 4 tokens per block of 256 threads
template <bool ahead>
static __global__ void qwen4_prompt_lo(const qwen4_prompt_lo_params p) {
    ggml_cuda_pdl_lc();

    const int it = blockIdx.x*(blockDim.x/(QWEN4_P_LO/4)) + threadIdx.x/(QWEN4_P_LO/4);
    const int i4 = threadIdx.x % (QWEN4_P_LO/4);
    if (it >= p.n_tokens) {
        return; // whole warps
    }

    ggml_cuda_pdl_sync();

    const auto load_down = [&](const int k) {
        return p.down != nullptr ? ((const float4 *) (p.down + it*p.s_down))[k] : qwen4_prompt_sum_parts<ahead>(p.parts, p.n_down, p.n_tokens, it, k);
    };
    const auto load_scaled = [&](const int k) {
        const float4 v  = load_down(k);
        const float4 lo = make_float4(p.scale * v.x + p.bias, p.scale * v.y + p.bias, p.scale * v.z + p.bias, p.scale * v.w + p.bias);
        ((float4 *) (p.lo + it*p.s_lo))[k] = lo;
        return lo;
    };
    const float4 lo = load_scaled(i4);
#pragma unroll 1
    for (int k = QWEN4_P_LO/4 + i4; k < p.n_down/4; k += QWEN4_P_LO/4) {
        load_scaled(k);
    }

    const float4 s = make_float4(ggml_cuda_op_silu_single(lo.x), ggml_cuda_op_silu_single(lo.y), ggml_cuda_op_silu_single(lo.z), ggml_cuda_op_silu_single(lo.w));
    qwen4_prompt_store_rows(p.rows + int64_t(4*i4/QK8_1_MMQ)*p.n_tokens + it, 4*i4 % QK8_1_MMQ, s, p.round_fast, true);
}

struct qwen4_prompt_mix_params {
    const char           * up;       // Q8_0 [256, 4*n_embd]
    const block_q8_1_mmq * y;        // the rows of qwen4_prompt_lo
    const float          * residual;
    const float          * factors;  // 4 per token
    const float          * gamma;
    float                * dst;
    block_q8_1_mmq       * rows;     // of dst, or nullptr
    int                    n_rows;   // tokens of the whole block, this job can have a part of them

    int64_t s_r1;
    int64_t s_r2;
    int64_t s_gamma;
    int64_t s_dst;

    int   n_tokens;
    float scale;
    float zero; // not a constant, see qwen4_hc_up_mix
    bool  round_fast;
    bool  up_is_weight;
};

// the shared memory of a block: the rows of the up matrix with their scales behind the values, then a step of tokens
struct qwen4_prompt_mix_shared {
    int up[QWEN4_P_HC*QWEN4_P_MIX_VALUES][QWEN4_P_ROW_BYTES/4];
    union {
        block_q8_1_mmq y  [QWEN4_P_LO/QK8_1_MMQ][QWEN4_P_MIX_COLS];
        float          mix[QWEN4_P_MIX_COLS][QWEN4_P_MIX_VALUES + 4]; // padded against bank conflicts
    };
};
static_assert(sizeof(qwen4_prompt_mix_shared) <= 48*1024, "two blocks have to fit into an SM");

// The up matmul of Q8_0 rows with the sums of mul_mat_q (k = 256: one step, so no tile is split), then dsv4_hc_pre with the gate.
// A block computes 32 values of the mean for a part of the tokens. Warp w has the values 16*(w/4) to 16*(w/4) + 15 of all four streams
// and the columns 8*(w%4) to 8*(w%4) + 7 of a step, so each lane adds up its own values over the streams.
__launch_bounds__(256, 2)
static __global__ void qwen4_prompt_mix(const qwen4_prompt_mix_params p) {
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int nblocks = QWEN4_P_LO/QK8_0;
    constexpr int n_rows  = QWEN4_P_HC*QWEN4_P_MIX_VALUES;
    constexpr int J       = QWEN4_P_MIX_COLS;

    extern __shared__ float4 data_qwen4_prompt[];
    qwen4_prompt_mix_shared & s = *(qwen4_prompt_mix_shared *) data_qwen4_prompt;

    const int lane = threadIdx.x;
    const int tid  = threadIdx.y*WARP_SIZE + lane;
    const int i0   = blockIdx.x*QWEN4_P_MIX_VALUES; // the first value of the mean

    const int ngroups = (p.n_tokens + tile_C::J - 1)/tile_C::J; // of 8 columns
    const int col_begin = int64_t(blockIdx.y    )*ngroups/gridDim.y*tile_C::J;
    const int col_end   = min(int(int64_t(blockIdx.y + 1)*ngroups/gridDim.y*tile_C::J), p.n_tokens);

    // only weights, which no job writes, are read before the wait
    if (!p.up_is_weight) {
        ggml_cuda_pdl_sync();
    }
    {
        // each thread has half a row: 4 blocks of a half scale and 32 values
        const int row  = tid % n_rows;
        const int half = tid / n_rows;
        const int4 * src = (const int4 *) (p.up + int64_t(row/QWEN4_P_MIX_VALUES*QWEN4_P_EMBD + i0 + row % QWEN4_P_MIX_VALUES)*QWEN4_P_ROW_BYTES) + 8*half;
        int w[36];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int4 t = src[k];
            w[4*k + 0] = t.x;
            w[4*k + 1] = t.y;
            w[4*k + 2] = t.z;
            w[4*k + 3] = t.w;
        }
        // the second half starts 8 bytes behind a multiple of 16
#pragma unroll
        for (int k = 0; k < 34; ++k) {
            w[k] = half ? w[k + 2] : w[k];
        }
        int * dst = s.up[row];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[32*half + 16*j + 0 + i] = (int) __funnelshift_r((unsigned) w[17*j + i], (unsigned) w[17*j + i + 1], 16);
                dst[32*half + 16*j + 8 + i] = w[17*j + 9 + i];
            }
            dst[QWEN4_P_LO/4 + 2*half + j] = (w[17*j + 0] & 0xffff) | (int) ((unsigned) w[17*j + 8] & 0xffff0000u);
        }
    }

    // the next job can start and request its weights
    ggml_cuda_pdl_lc();
    if (p.up_is_weight) {
        ggml_cuda_pdl_sync();
    }

    const int ihalf  = (threadIdx.y/4)*tile_C::I;
    const int j_warp = (threadIdx.y%4)*tile_C::J;

    float gm[QWEN4_P_HC][2];
#pragma unroll
    for (int is = 0; is < QWEN4_P_HC; ++is) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            gm[is][r] = p.gamma[is*p.s_gamma + i0 + ihalf + tile_C::get_i(2*r)];
        }
    }

    for (int col0 = col_begin; col0 < col_end; col0 += J) {
        const bool active = col0 + j_warp < col_end;

        float xs[QWEN4_P_HC][tile_C::ne];
        float fs[QWEN4_P_HC][2];
        if (active) {
#pragma unroll
            for (int is = 0; is < QWEN4_P_HC; ++is) {
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const int col = min(col0 + j_warp + tile_C::get_j(l), p.n_tokens - 1);
                    xs[is][l] = p.residual[col*p.s_r2 + is*p.s_r1 + i0 + ihalf + tile_C::get_i(l)];
                    if (l < 2) {
                        fs[is][l] = p.factors[col*QWEN4_P_HC + is];
                    }
                }
            }
        }
        {
            constexpr int nchunks = sizeof(block_q8_1_mmq)/sizeof(int4);
            constexpr int ncopies = QWEN4_P_LO/QK8_1_MMQ*J*nchunks;
#pragma unroll
            for (int l0 = 0; l0 < ncopies; l0 += 256) {
                const int l   = l0 + tid;
                const int col = col0 + l/nchunks % J;
                if (l < ncopies && col < col_end) {
                    ((int4 *) &s.y[l/nchunks/J][l/nchunks % J])[l % nchunks] = ((const int4 *) (p.y + int64_t(l/nchunks/J)*p.n_tokens + col))[l % nchunks];
                }
            }
        }
        __syncthreads();

        float mix[tile_C::ne];
        if (active) {
            float sum[QWEN4_P_HC][tile_C::ne] = {{0.0f}};
#pragma unroll
            for (int b = 0; b < nblocks; ++b) {
                const block_q8_1_mmq * yb = &s.y[b/4][j_warp];
                tile_B B;
                load_generic(B, (const int *) yb + 4 + (b % 4)*QI8_1, sizeof(block_q8_1_mmq)/sizeof(int));
                float dB[2];
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    dB[l] = yb[tile_C::get_j(l)].d4[b % 4];
                }
#pragma unroll
                for (int is = 0; is < QWEN4_P_HC; ++is) {
                    tile_A A;
                    float  dA[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int * row = s.up[is*QWEN4_P_MIX_VALUES + ihalf + 8*r + lane/4];
                        A.x[0 + r] = row[8*b + lane%4 + 0];
                        A.x[2 + r] = row[8*b + lane%4 + 4];
                        dA[r] = __half2float(((const half *) (row + QWEN4_P_LO/4))[b]);
                    }
                    tile_C C;
                    mma(C, A, B);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        sum[is][l] += C.x[l]*dA[l/2]*dB[l%2]; // as in ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma
                    }
                }
            }

#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                float res = p.zero;
#pragma unroll
                for (int is = 0; is < QWEN4_P_HC; ++is) {
                    // the value of the normed stream, two products as in qwen4_prompt_norm
                    const float xv = __fmul_rn(__fmul_rn(fs[is][l%2], xs[is][l]), gm[is][l/2]);
                    res = fmaf(xv, 1.0f / (1.0f + expf(-sum[is][l])), res);
                }
                mix[l] = p.scale * res;
            }
        }
        __syncthreads(); // the values take the place of y
        if (active) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                s.mix[j_warp + tile_C::get_j(l)][ihalf + tile_C::get_i(l)] = mix[l];
            }
        }
        __syncthreads();

        // 8 lanes have the 32 values of a token
        {
            static_assert(J*QWEN4_P_MIX_VALUES/4 == 256, "each thread has 4 values");
            const int    j     = tid/8;
            const int    i     = 4*(tid % 8);
            const bool   write = col0 + j < col_end;
            const float4 v     = *(const float4 *) &s.mix[j][i];
            if (write) {
                *(float4 *) (p.dst + (col0 + j)*p.s_dst + i0 + i) = v;
            }
            if (p.rows != nullptr) {
                qwen4_prompt_store_rows(p.rows + int64_t(i0/QK8_1_MMQ)*p.n_rows + col0 + j, i0 % QK8_1_MMQ + i, v, p.round_fast, write);
            }
        }
        __syncthreads(); // the next step overwrites the values
    }
}

// rms_norm_mul_sigmoid_f32 for prompt blocks: the output of a gated delta net. A warp computes one row of 128 values, a block 8 heads of
// a token and not 1: the launch of 32,768 blocks took longer than their work. Also the rows for the output matmul
__launch_bounds__(256, 4)
static __global__ void qwen4_prompt_norm_gate(
        const float * x, const float * mul, const float * gate, float * dst, block_q8_1_mmq * rows, const int ncols, const float eps, const int nheads, const int n_tokens,
        const int64_t sx1, const int64_t sx2, const int64_t sg1, const int64_t sg2, const bool round_fast) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int head = blockIdx.x*blockDim.y + threadIdx.y;
    const int it   = blockIdx.y;

    ggml_cuda_pdl_sync();

    const float4 xs = ((const float4 *) (x    + it*sx2 + head*sx1))[tid];
    const float4 gs = ((const float4 *) (gate + it*sg2 + head*sg1))[tid];
    const float4 m  = ((const float4 *) mul)[tid];

    // the same arithmetic as in rms_norm_mul_sigmoid_f32
    float tmp = 0.0f;
    tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    tmp = warp_reduce_sum(tmp);
    const float scale = rsqrtf(__fadd_rn(tmp / ncols, eps));

    float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    r.x *= m.x;
    r.y *= m.y;
    r.z *= m.z;
    r.w *= m.w;

    r.x *= 1.0f / (1.0f + expf(-gs.x));
    r.y *= 1.0f / (1.0f + expf(-gs.y));
    r.z *= 1.0f / (1.0f + expf(-gs.z));
    r.w *= 1.0f / (1.0f + expf(-gs.w));

    ((float4 *) (dst + (int64_t(it)*nheads + head)*ncols))[tid] = r;
    if (rows != nullptr) {
        qwen4_prompt_store_rows(rows + int64_t(head)*n_tokens + it, 4*tid, r, round_fast, true); // 128 values per head
    }
}

// unary_gated_op_kernel for prompt blocks: dst = op(x)*g with 4 values per thread, also as the rows for the next matmul
// log2_n: length of a row of dst, log2_ne0: length of a row for the matmul, a reshape of dst
template <bool is_silu>
static __global__ void qwen4_prompt_gated(
        const float * x, const float * g, float * dst, block_q8_1_mmq * rows, const unsigned int n_values, const int log2_n, const int log2_ne0, const int n_tokens,
        const int64_t sx, const int64_t sg, const bool round_fast) {
    ggml_cuda_pdl_lc();
    const unsigned int i = 4*(blockIdx.x*blockDim.x + threadIdx.x);
    if (i >= n_values) {
        return; // whole warps
    }

    ggml_cuda_pdl_sync();

    const unsigned int row = i >> log2_n;
    const unsigned int col = i & ((1u << log2_n) - 1);
    const float4 xs = *(const float4 *) (x + row*sx + col);
    const float4 gs = *(const float4 *) (g + row*sg + col);

    const auto op = [](const float v) { return is_silu ? ggml_cuda_op_silu_single(v) : 1.0f / (1.0f + expf(-v)); };
    const float4 r = make_float4(op(xs.x) * gs.x, op(xs.y) * gs.y, op(xs.z) * gs.z, op(xs.w) * gs.w);
    *(float4 *) (dst + i) = r;
    if (rows != nullptr) {
        const unsigned int k = i & ((1u << log2_ne0) - 1);
        qwen4_prompt_store_rows(rows + int64_t(k/QK8_1_MMQ)*n_tokens + (i >> log2_ne0), k % QK8_1_MMQ, r, round_fast, true);
    }
}
