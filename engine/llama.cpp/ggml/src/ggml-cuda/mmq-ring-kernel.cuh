#pragma once

// The device code of mmq-ring.cu, a header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "common-math.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq-config.cuh"
#include "mmq-ring-split.h"

using namespace ggml_cuda_mma;

// mul_mat_q loads a tile, multiplies, loads, multiplies. Here one stage is copied with cp.async while the one before it is
// multiplied. A stage holds 128 values of k of the I weight rows and of the J columns of src1:
// - the weights as they are in the file, 4 blocks of 34 bytes per row, from the 16 byte boundary before them
// - block_q8_1_mmq, the 4 scales and 128 int8 of each column
// A block of threads works on several tiles one after the other and copies the first stage of the next tile in time.
// It reads all of k, so there are no edges to join in a second job. The sums are split and added as mul_mat_q and
// mul_mat_q_stream_k_fixup do it, see mmq-ring-split.h.

static constexpr int MMQ_RING_NTHREADS = 256;
static constexpr int MMQ_RING_NSTAGES  = 2;
static constexpr int MMQ_RING_K        = 128; // values of k per stage
static constexpr int MMQ_RING_NCHUNKS  = 9;   // chunks of 16 bytes per row or column
static constexpr int MMQ_RING_STRIDE   = 16*MMQ_RING_NCHUNKS;

static_assert(sizeof(block_q8_1_mmq) == MMQ_RING_STRIDE, "a column of a stage is one block_q8_1_mmq");
static_assert((QK8_1_MMQ/QK8_0)*sizeof(block_q8_0) + 8 == MMQ_RING_STRIDE, "a row of a stage starts at a multiple of 16 bytes or 8 bytes behind it");

static constexpr __host__ __device__ int mmq_ring_nbytes_stage(const int I, const int J) {
    return (I + J)*MMQ_RING_STRIDE;
}

struct mmq_ring_params {
    const char * x;
    const char * y;
    float      * dst;

    int nrows_x;
    int ncols;
    int nstages; // per row of src0
    int stride_col_dst;
    int64_t row_bytes;

    int nti; // tiles
    int ntj;

    mmq_ring_split split;
};

// The 32 values of block b of the rows g and g + 8 of a tile, and their scales. p0, p1: the rows in shared memory.
static __device__ __forceinline__ void mmq_ring_load_a(tile<16, 8, int> & A, float (&dA)[2], const char * p0, const char * p1, const int b) {
    const int t = threadIdx.x % 4;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const char * p = (r == 0 ? p0 : p1) + b*sizeof(block_q8_0);
        dA[r] = __half2float(*(const half *) p);
        if (b % 2 == 0) {
            // the values start 2 bytes behind a 4 byte boundary
            const unsigned int * w = (const unsigned int *) p;
            A.x[0 + r] = __funnelshift_r(w[t + 0], w[t + 1], 16);
            A.x[2 + r] = __funnelshift_r(w[t + 4], w[t + 5], 16);
        } else {
            const int * w = (const int *) (p + 2);
            A.x[0 + r] = w[t + 0];
            A.x[2 + r] = w[t + 4];
        }
    }
}

// NTX: tiles of 16 rows per warp, NCG: groups of columns, each warp has one group
// has_split: mul_mat_q splits some tiles, this needs a second set of sums
template <int I, int J, int NTX, int NCG, bool has_split>
__launch_bounds__(MMQ_RING_NTHREADS, 1)
static __global__ void mul_mat_q8_0_ring(const mmq_ring_params p) {
#ifdef CP_ASYNC_AVAILABLE
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int nwarps  = MMQ_RING_NTHREADS/WARP_SIZE;
    constexpr int NJ      = J/NCG/tile_C::J; // tiles of 8 columns per warp
    constexpr int nblocks = QK8_1_MMQ/QK8_0; // blocks of 32 values per stage
    static_assert(I/(NTX*tile_C::I)*NCG == nwarps, "bad distribution of the tile");
    static_assert(NJ*NCG*tile_C::J == J,            "bad distribution of the tile");
    constexpr int nbytes_stage = mmq_ring_nbytes_stage(I, J);
    constexpr int ncopies      = (I + J)*MMQ_RING_NCHUNKS;

    extern __shared__ char data_mmq_ring[];

    const int tid     = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int i_warp  = (threadIdx.y / NCG)*NTX*tile_C::I;
    const int j_warp  = (threadIdx.y % NCG)*NJ*tile_C::J;
    const int ntiles  = p.nti*p.ntj;

    const auto load_stage = [&](const int buf, const mmq_ring_cursor & c) {
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(data_mmq_ring + buf*nbytes_stage);
        const int row0 = (c.tile / p.ntj)*I;
        const int col0 = (c.tile % p.ntj)*J;
        const char * x = p.x + int64_t(c.stage)*(nblocks*sizeof(block_q8_0)) - (c.stage % 2)*8;
        const char * y = p.y + (int64_t(c.stage)*p.ncols + col0)*sizeof(block_q8_1_mmq);
#pragma unroll
        for (int l0 = 0; l0 < ncopies; l0 += MMQ_RING_NTHREADS) {
            const int l = l0 + tid;
            if (l < I*MMQ_RING_NCHUNKS) {
                const int row = min(row0 + l/MMQ_RING_NCHUNKS, p.nrows_x - 1);
                cp_async_cg_16<0>(dst + 16*l, x + row*p.row_bytes + 16*(l % MMQ_RING_NCHUNKS));
            } else if (l < ncopies) {
                const int ly = l - I*MMQ_RING_NCHUNKS;
                if (col0 + ly/MMQ_RING_NCHUNKS < p.ncols) {
                    cp_async_cg_16<0>(dst + 16*l, y + 16*ly);
                }
            }
        }
    };

    float sum[NTX][NJ][tile_C::ne] = {{{0.0f}}}; // of the current part of k
    [[maybe_unused]] float acc[has_split ? NTX : 1][NJ][tile_C::ne] = {{{0.0f}}}; // of the parts before it

    const int tile0 = int64_t(blockIdx.x    )*ntiles / gridDim.x;
    const int tile1 = int64_t(blockIdx.x + 1)*ntiles / gridDim.x;

    mmq_ring_cursor cur;
    cur.start(p.split, tile0, p.ntj, p.nstages, I, J);
    load_stage(0, cur);
    cp_async_commit_group();

    for (int buf = 0; ; buf ^= 1) {
        mmq_ring_cursor next = cur;
        const mmq_ring_end end      = next.advance(p.split, p.ntj, p.nstages, I, J);
        const bool         has_next = next.tile < tile1;
        if (has_next) {
            load_stage(buf ^ 1, next);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();

        const int row0 = (cur.tile / p.ntj)*I + i_warp;
        const int col0 = (cur.tile % p.ntj)*J + j_warp;

        // warps without rows or columns only wait for the others
        if (row0 < p.nrows_x && col0 < p.ncols) {
            const char * xs = data_mmq_ring + buf*nbytes_stage + (i_warp + threadIdx.x/4)*MMQ_RING_STRIDE + (cur.stage % 2)*8;
            const char * ys = data_mmq_ring + buf*nbytes_stage + (I + j_warp)*MMQ_RING_STRIDE;

            tile_A A [NTX][nblocks];
            float  dA[NTX][nblocks][2];
#pragma unroll
            for (int n = 0; n < NTX; ++n) {
#pragma unroll
                for (int b = 0; b < nblocks; ++b) {
                    mmq_ring_load_a(A[n][b], dA[n][b], xs + (16*n + 0)*MMQ_RING_STRIDE, xs + (16*n + 8)*MMQ_RING_STRIDE, b);
                }
            }

#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
                const int   * y_qs = (const int   *) (ys + jn*tile_C::J*MMQ_RING_STRIDE) + 4;
                const float * y_df = (const float *) (ys + jn*tile_C::J*MMQ_RING_STRIDE);
#pragma unroll
                for (int b = 0; b < nblocks; ++b) {
                    tile_B B;
                    load_generic(B, y_qs + b*QI8_1, MMQ_RING_STRIDE/int(sizeof(int)));

                    float dB[tile_C::ne/2];
#pragma unroll
                    for (int l = 0; l < tile_C::ne/2; ++l) {
                        dB[l] = y_df[tile_C::get_j(l)*(MMQ_RING_STRIDE/int(sizeof(float))) + b];
                    }

#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        tile_C C;
                        mma(C, A[n][b], B);
#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            sum[n][jn][l] += C.x[l]*dA[n][b][l/2]*dB[l%2]; // as in ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma
                        }
                    }
                }
            }

            if (end != MMQ_RING_END_NONE) {
                [[maybe_unused]] const bool split = cur.is_split();
#pragma unroll
                for (int n = 0; n < NTX; ++n) {
#pragma unroll
                    for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            float value = sum[n][jn][l];
                            sum[n][jn][l] = 0.0f;
                            if constexpr (has_split) {
                                if (end == MMQ_RING_END_PART) {
                                    acc[n][jn][l] += value;
                                    continue;
                                }
                                if (split) {
                                    value += acc[n][jn][l];
                                    acc[n][jn][l] = 0.0f;
                                }
                            }
                            const int i = row0 + 16*n + tile_C::get_i(l);
                            const int j = col0 + tile_C::J*jn + tile_C::get_j(l);
                            if (i < p.nrows_x && j < p.ncols) {
                                p.dst[int64_t(j)*p.stride_col_dst + i] = value;
                            }
                        }
                    }
                }
            }
        }

        if (!has_next) {
            break;
        }
        __syncthreads(); // the next copies overwrite this stage
        cur = next;
    }
#else
    GGML_UNUSED_VARS(p);
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// The work of mul_mat_q in the same order and with the same cuts: one block per SM goes through its part of all tiles, k first. It writes the
// tiles that it ends to dst and the sums of the last one, if it does not end it, to tmp. mul_mat_q_stream_k_fixup adds them as before.
// Against mul_mat_q8_0_ring: no SM is left without work if there are few tiles. And 16 warps with half of the registers: the 8 warps of
// the 128 x 128 ring need 247 registers per thread, so no more fit, and they wait for more than half of the time.
struct mmq_line_params {
    const char * x;
    const char * y;
    float      * dst;
    float      * tmp;

    int     nrows_x;
    int     ncols;
    int     nstages; // per row of src0
    int     stride_col_dst;
    int64_t row_bytes;
    int     nti;     // tiles
    int     ntj;
    int     nblocks; // of mul_mat_q. As many as tiles: no cuts, a block here can have several tiles
};

static constexpr int MMQ_LINE_NTHREADS = 512;

__launch_bounds__(MMQ_LINE_NTHREADS, 1)
static __global__ void mul_mat_q8_0_line(const mmq_line_params p) {
#ifdef CP_ASYNC_AVAILABLE
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int I       = MMQ_RING_TILE;
    constexpr int J       = MMQ_RING_TILE;
    constexpr int NCG     = 2;                // groups of columns, each warp has one group and 16 rows
    constexpr int NJ      = J/NCG/tile_C::J;  // tiles of 8 columns per warp
    constexpr int nblocks = QK8_1_MMQ/QK8_0;  // blocks of 32 values per stage
    static_assert(I/tile_C::I*NCG*WARP_SIZE == MMQ_LINE_NTHREADS, "bad distribution of the tile");
    constexpr int nbytes_stage = mmq_ring_nbytes_stage(I, J);
    constexpr int ncopies      = (I + J)*MMQ_RING_NCHUNKS;

    extern __shared__ char data_mmq_ring[];

    const int tid    = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int i_warp = (threadIdx.y / NCG)*tile_C::I;
    const int j_warp = (threadIdx.y % NCG)*NJ*tile_C::J;

    // stages in the order of mul_mat_q: k first, then the columns of tiles
    const int ntiles = p.nti*p.ntj;
    const auto cut = [&](const int b) {
        if (p.nblocks == ntiles) {
            return int(int64_t(b)*ntiles / gridDim.x)*p.nstages;
        }
        // as in mul_mat_q with blocks of 32 values, in steps of 256
        const int kb_tile = p.nstages*nblocks;
        int kbc = int64_t(b)*(int64_t(ntiles)*kb_tile) / gridDim.x;
        kbc -= (kbc % kb_tile) % (MMQ_RING_STAGES_ITER*nblocks);
        return kbc / nblocks;
    };
    const int end = cut(blockIdx.x + 1);
    int       pos = cut(blockIdx.x);
    if (pos == end) {
        return;
    }

    const auto load_stage = [&](const int buf, const int s) {
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(data_mmq_ring + buf*nbytes_stage);
        const int t     = s / p.nstages;
        const int stage = s % p.nstages;
        const int row0  = (t / p.ntj)*I;
        const int col0  = (t % p.ntj)*J;
        const char * x = p.x + int64_t(stage)*(nblocks*sizeof(block_q8_0)) - (stage % 2)*8;
        const char * y = p.y + (int64_t(stage)*p.ncols + col0)*sizeof(block_q8_1_mmq);
#pragma unroll
        for (int l0 = 0; l0 < ncopies; l0 += MMQ_LINE_NTHREADS) {
            const int l  = l0 + tid;
            const int ly = l - I*MMQ_RING_NCHUNKS;
            if (ly < 0) {
                const int row = min(row0 + l/MMQ_RING_NCHUNKS, p.nrows_x - 1);
                cp_async_cg_16<0>(dst + 16*l, x + row*p.row_bytes + 16*(l % MMQ_RING_NCHUNKS));
            } else if (l < ncopies && col0 + ly/MMQ_RING_NCHUNKS < p.ncols) {
                cp_async_cg_16<0>(dst + 16*l, y + 16*ly);
            }
        }
    };

    float sum[NJ][tile_C::ne] = {{0.0f}};

    load_stage(0, pos);
    cp_async_commit_group();
    for (int buf = 0; ; buf ^= 1) {
        const bool has_next = pos + 1 < end;
        if (has_next) {
            load_stage(buf ^ 1, pos + 1);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();

        const int t        = pos / p.nstages;
        const int stage    = pos % p.nstages;
        const int row0     = (t / p.ntj)*I + i_warp;
        const int col0     = (t % p.ntj)*J + j_warp;
        const bool tile_ends = stage == p.nstages - 1;

        // warps without rows or columns only wait for the others
        if (row0 < p.nrows_x && col0 < p.ncols) {
            const char * xs = data_mmq_ring + buf*nbytes_stage + (i_warp + threadIdx.x/4)*MMQ_RING_STRIDE + (stage % 2)*8;
            const char * ys = data_mmq_ring + buf*nbytes_stage + (I + j_warp)*MMQ_RING_STRIDE;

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
                    mma(C, A[b], B);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        sum[jn][l] += C.x[l]*dA[b][l/2]*dB[l%2]; // as in ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma
                    }
                }
            }

            if (tile_ends || !has_next) {
#pragma unroll
                for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const float value = sum[jn][l];
                        sum[jn][l] = 0.0f;
                        const int i = row0 + tile_C::get_i(l);
                        const int j = col0 + jn*tile_C::J + tile_C::get_j(l);
                        if (i < p.nrows_x && j < p.ncols) {
                            if (tile_ends) {
                                p.dst[int64_t(j)*p.stride_col_dst + i] = value;
                            } else {
                                p.tmp[int64_t(blockIdx.x)*(I*J) + (j % J)*I + i % I] = value;
                            }
                        }
                    }
                }
            }
        }

        if (!has_next) {
            break;
        }
        __syncthreads(); // the next copies overwrite this stage
        ++pos;
    }
#else
    GGML_UNUSED_VARS(p);
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}
