#pragma once

// q8-flow: mul_mat_q8_0_ring with the same stages, sums and cuts, but less work around the tensor cores.
// A header so that tools/cuda-5090/mm-check can run it on the CPU. Why each part (generated code of the ring kernel, 128 x 128, one stage):
// - An integer sum of the tensor cores became a float (I2FP, half speed) and then was multiplied with the scale of the weights. Here the
//   sum starts at the bits of 12582912.0f, so it already is the float 12582912 + sum, and one FFMA takes that away and multiplies:
//   fma(12582912 + sum, d, -(12582912*d)). |sum| is at most 32*127*127 < 2^22 and d has 11 bits, so both operands are exact and the only
//   rounding is that of sum*d, as before.
// - The ring kernel divides by the number of columns of tiles three times per stage and multiplies the addresses of each copy. Here the
//   tile goes on with an addition and each warp copies whole rows, so most addresses are constants.
// - The addresses of the results are additions too.

#include "mmq-ring-kernel.cuh"

static constexpr float MMQ_FLOW_BIAS = 12582912.0f; // 1.5*2^23, one unit is 1

// The cursor of the ring kernel, with the row and the column of the tile kept in place of divisions
struct mmq_flow_cursor {
    int tile;
    int tile_row;
    int tile_col;
    int stage;
    int part_begin;
    int part_end;
    int last_begin;
    uint32_t parts;

    __device__ __forceinline__ void part_before(const int end) {
        part_end   = end;
        part_begin = mmq_ring_highest_bit(parts & ((uint32_t(1) << end) - 1));
    }

    template <bool has_split>
    __device__ __forceinline__ void start(const mmq_ring_split & split, const int nstages, const int I, const int J) {
        if constexpr (has_split) {
            const int tile_ref = (tile_row*I/MMQ_RING_TILE)*split.ntj + tile_col*J/MMQ_RING_TILE;
            parts      = 1 | (tile_ref < MMQ_RING_MAX_SPLIT ? split.mask[tile_ref] : 0);
            last_begin = mmq_ring_highest_bit(parts);
            if (last_begin != 0) {
                part_before(last_begin);
                stage = part_begin*MMQ_RING_STAGES_ITER;
                return;
            }
        }
        last_begin = 0;
        part_begin = 0;
        part_end   = nstages/MMQ_RING_STAGES_ITER;
        stage      = 0;
    }

    template <bool has_split>
    __device__ __forceinline__ mmq_ring_end advance(const mmq_ring_split & split, const int ntj, const int nstages, const int I, const int J) {
        ++stage;
        if (has_split && stage < part_end*MMQ_RING_STAGES_ITER) {
            return MMQ_RING_END_NONE;
        }
        if (stage == nstages) {
            ++tile;
            if (++tile_col == ntj) {
                tile_col = 0;
                ++tile_row;
            }
            start<has_split>(split, nstages, I, J);
            return MMQ_RING_END_TILE;
        }
        if constexpr (has_split) {
            if (part_begin == 0) {
                part_begin = last_begin;
                part_end   = nstages/MMQ_RING_STAGES_ITER;
            } else {
                part_before(part_begin);
            }
            stage = part_begin*MMQ_RING_STAGES_ITER;
            return MMQ_RING_END_PART;
        }
        return MMQ_RING_END_NONE;
    }
};

// D = A*B + the bits of MMQ_FLOW_BIAS, a float
static __device__ __forceinline__ void mmq_flow_mma(tile<16, 8, int> & D, const tile<16, 8, int> & A, const tile<8, 8, int> & B, const int bias) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        D.x[l] = bias; // for mm-check, the instruction writes D
    }
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(D.x[0]), "=r"(D.x[1]), "=r"(D.x[2]), "=r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]), "r"(bias));
}

static __device__ __forceinline__ float mmq_flow_as_float(const int x) {
    return __uint_as_float((unsigned) x);
}

// nwarps: 8, with 16 it is 4 % slower on the RTX 5090. Half of the warps copy weights, the others columns. The rows of the matrix must fill the tiles.
template <int I, int J, int nwarps, int NCG, bool has_split>
__launch_bounds__(nwarps*32, 1)
static __global__ void mul_mat_q8_0_flow(const mmq_ring_params p) {
#ifdef CP_ASYNC_AVAILABLE
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int NTX     = I*NCG/tile_C::I/nwarps; // tiles of 16 rows per warp
    constexpr int NJ      = J/NCG/tile_C::J;        // tiles of 8 columns per warp
    constexpr int nblocks = QK8_1_MMQ/QK8_0;        // blocks of 32 values per stage
    static_assert(NTX*tile_C::I*nwarps == I*NCG && NJ*NCG*tile_C::J == J, "bad distribution of the tile");
    constexpr int stride       = MMQ_RING_STRIDE;
    constexpr int nbytes_stage = mmq_ring_nbytes_stage(I, J);
    constexpr int rows_copy    = I/(nwarps/2); // rows of weights that a warp copies
    constexpr int cols_copy    = J/(nwarps/2);
    static_assert(rows_copy % 4 == 0 && rows_copy <= WARP_SIZE && cols_copy*MMQ_RING_NCHUNKS % 4 == 0, "bad distribution of the copies");

    extern __shared__ char data_mmq_ring[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int i_warp = (warp / NCG)*NTX*tile_C::I;
    const int j_warp = (warp % NCG)*NJ*tile_C::J;
    const int ntiles = p.nti*p.ntj;
    const int bias   = (int) __float_as_uint(MMQ_FLOW_BIAS);

    const bool         copies_x = warp < nwarps/2;
    const int          w2       = warp % (nwarps/2);
    const unsigned int shared0  = ggml_cuda_cvta_generic_to_shared(data_mmq_ring);
    // of 16 byte pieces: 8 lanes copy the first 8 of a row, then a lane copies the last one of each row. The columns are in one piece
    const unsigned int dst_x  = shared0 + (w2*rows_copy + lane/8)*stride + 16*(lane % 8);
    const unsigned int dst_x8 = shared0 + (w2*rows_copy + lane  )*stride + 16*8;
    const unsigned int dst_y  = shared0 + (I + w2*cols_copy)*stride + 16*lane;
    const int64_t      off_x  = (w2*rows_copy + lane/8)*p.row_bytes + 16*(lane % 8);
    const int64_t      off_x8 = (w2*rows_copy + lane  )*p.row_bytes + 16*8;
    const int64_t      off_y  = w2*cols_copy*stride + 16*lane;
    const int64_t      row4   = 4*p.row_bytes;

    const auto load_stage = [&](const int buf, const mmq_flow_cursor & c) {
        const unsigned int b = buf*nbytes_stage;
        if (copies_x) {
            const char * x = p.x + int64_t(c.tile_row*I)*p.row_bytes + int64_t(c.stage)*(nblocks*sizeof(block_q8_0)) - (c.stage % 2)*8;
            const char * s = x + off_x;
#pragma unroll
            for (int k = 0; k < rows_copy/4; ++k) {
                cp_async_cg_16<0>(dst_x + b + k*4*stride, s);
                s += row4;
            }
            if (lane < rows_copy) {
                cp_async_cg_16<0>(dst_x8 + b, x + off_x8);
            }
        } else {
            // whole tiles as in mul_mat_q: src1 has room behind its end, and columns that are not there are not written
            const char * y = p.y + (int64_t(c.stage)*p.ncols + c.tile_col*J)*sizeof(block_q8_1_mmq) + off_y;
#pragma unroll
            for (int l = 0; l < cols_copy*MMQ_RING_NCHUNKS; l += WARP_SIZE) {
                if (l + WARP_SIZE <= cols_copy*MMQ_RING_NCHUNKS || l + lane < cols_copy*MMQ_RING_NCHUNKS) {
                    cp_async_cg_16<0>(dst_y + b + 16*l, y + 16*l);
                }
            }
        }
    };

    float sum[NTX][NJ][tile_C::ne] = {{{0.0f}}}; // of the current part of k
    [[maybe_unused]] float acc[has_split ? NTX : 1][NJ][tile_C::ne] = {{{0.0f}}}; // of the parts before it

    const int tile0 = int64_t(blockIdx.x    )*ntiles / gridDim.x;
    const int tile1 = int64_t(blockIdx.x + 1)*ntiles / gridDim.x;

    mmq_flow_cursor cur;
    cur.tile     = tile0;
    cur.tile_row = tile0 / p.ntj;
    cur.tile_col = tile0 % p.ntj;
    cur.start<has_split>(p.split, p.nstages, I, J);
    load_stage(0, cur);
    cp_async_commit_group();

    for (int buf = 0; ; buf ^= 1) {
        mmq_flow_cursor next = cur;
        const mmq_ring_end end      = next.advance<has_split>(p.split, p.ntj, p.nstages, I, J);
        const bool         has_next = next.tile < tile1;
        if (has_next) {
            load_stage(buf ^ 1, next);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();

        const char * stage = data_mmq_ring + buf*nbytes_stage;
        const char * xs    = stage + (i_warp + lane/4)*stride + (cur.stage % 2)*8;
        const char * ys    = stage + (I + j_warp)*stride;

        // the blocks one after the other: the sums of an element are added in the order of k, as in the ring kernel, and only the weights
        // of one block are in registers
#pragma unroll
        for (int b = 0; b < nblocks; ++b) {
            tile_A A [NTX];
            float  dA[NTX][2];
            float  mA[NTX][2];
#pragma unroll
            for (int n = 0; n < NTX; ++n) {
                mmq_ring_load_a(A[n], dA[n], xs + (16*n + 0)*stride, xs + (16*n + 8)*stride, b);
                mA[n][0] = -MMQ_FLOW_BIAS*dA[n][0];
                mA[n][1] = -MMQ_FLOW_BIAS*dA[n][1];
            }
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
                const int   * y_qs = (const int   *) (ys + jn*tile_C::J*stride) + 4;
                const float * y_df = (const float *) (ys + jn*tile_C::J*stride);
                tile_B B;
                load_generic(B, y_qs + b*QI8_1, stride/int(sizeof(int)));
                float dB[tile_C::ne/2];
#pragma unroll
                for (int l = 0; l < tile_C::ne/2; ++l) {
                    dB[l] = y_df[tile_C::get_j(l)*(stride/int(sizeof(float))) + b];
                }
#pragma unroll
                for (int n = 0; n < NTX; ++n) {
                    tile_C C;
                    mmq_flow_mma(C, A[n], B, bias);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const float t = fmaf(mmq_flow_as_float(C.x[l]), dA[n][l/2], mA[n][l/2]);
                        sum[n][jn][l] += t*dB[l%2]; // written as in the ring kernel, the compiler makes an FFMA of both
                    }
                }
            }
        }

        if (end == MMQ_RING_END_PART) {
            if constexpr (has_split) {
#pragma unroll
                for (int n = 0; n < NTX; ++n) {
#pragma unroll
                    for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            acc[n][jn][l] += sum[n][jn][l];
                            sum[n][jn][l]  = 0.0f;
                        }
                    }
                }
            }
        } else if (end == MMQ_RING_END_TILE) {
            if constexpr (has_split) {
                if (cur.last_begin != 0) {
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
#pragma unroll
                        for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                            for (int l = 0; l < tile_C::ne; ++l) {
                                sum[n][jn][l] += acc[n][jn][l];
                                acc[n][jn][l]  = 0.0f;
                            }
                        }
                    }
                }
            }
            static_assert(tile_C::ne == 4, "two rows of two columns, 8 rows apart");
            const int col   = cur.tile_col*J + j_warp + tile_C::get_j(0);
            const int64_t d = p.stride_col_dst;
            float * out = p.dst + int64_t(col)*d + cur.tile_row*I + i_warp + tile_C::get_i(0);
            const bool all = (cur.tile_col + 1)*J <= p.ncols;
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float * o = out + c*d;
                    if (all || col + jn*tile_C::J + c < p.ncols) {
#pragma unroll
                        for (int n = 0; n < NTX; ++n) {
                            o[16*n + 0] = sum[n][jn][c];
                            o[16*n + 8] = sum[n][jn][2 + c];
                        }
                    }
#pragma unroll
                    for (int n = 0; n < NTX; ++n) {
                        sum[n][jn][c]     = 0.0f;
                        sum[n][jn][2 + c] = 0.0f;
                    }
                }
                out += tile_C::J*d;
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
