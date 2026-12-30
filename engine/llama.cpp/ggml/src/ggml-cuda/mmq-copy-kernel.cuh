#pragma once

// copy-rows: Q4_K weights times 25 to 72 rows of src1. A step of Muse Glimmer that checks 64 copied tokens has 65. Same products, same order of the sums and
// the same bits as mul_mat_q with stream-k, but
// - the weights and the rows of src1 of the next 256 values of k are on their way into shared memory while the current ones are multiplied,
// - the weights stay packed in shared memory, each warp unpacks its own 16 rows into registers,
// - tiles of 72 columns and not of 80 or 128, and no float work for columns that nobody needs,
// - src1 has the layout of the few-row MMQ, so the matmuls of a layer share the converted rows, see [TAG_CONVERT_SCRATCH],
// - queries, keys, values and the gate are one job without second jobs that add up the parts.
// RTX 5090, 65 rows, us per layer: gate and up 226 -> 176, queries, keys, values and gate 112 -> 44, output of the attention 31 -> 24, ffn_down 111 -> 109, output matrix
// 450 less. Gate and up run at the power limit of the card: tiles of 64 rows, a ring of 3 stages, 32 rows per warp and longer pieces for the video memory are all slower.
// A header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "common-launch.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq-flow-kernel.cuh"
#include "muse.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

static constexpr int MMQ_COPY_TILE     = 128; // rows of a tile of mul_mat_q
static constexpr int MMQ_COPY_MAX_ROWS = 72;  // of src1
static constexpr int MMQ_COPY_BS       = sizeof(block_q4_K);
static constexpr int MMQ_COPY_NSTAGES  = 2;   // of the ring in shared memory, 3 are not faster
static_assert(MMQ_COPY_BS == 9*16, "a row of 256 values must be 9 pieces of 16 bytes");

struct mmq_copy_params {
    ggml_cuda_products p;        // with a gate: x[0] is up, x[1] gate, dst[0] their GLU
    const int4 *       y;
    float *            tmp;      // MMQ_COPY_CUT: the unfinished sums of each block
    int64_t            row_bytes;
    int                nunits;   // 256 values each
    int                ncols;
    int                ncg;      // groups of 8 columns at y
    int                nb[MUSE_MAX_PRODUCTS]; // blocks of mul_mat_q, if they cut k (stream-k), else 0
};

enum mmq_copy_mode {
    MMQ_COPY_PLAIN, // a tile has one block, k is not cut
    MMQ_COPY_WHOLE, // a tile has one block, which starts a new sum where mul_mat_q cuts k and adds the parts as mul_mat_q_stream_k_fixup does
    MMQ_COPY_CUT,   // the blocks of mul_mat_q, mmq_copy_add_parts adds the parts
};

static constexpr __host__ __device__ int mmq_copy_nbytes_stage(const int nw, const int ncg) {
    return nw*16*MMQ_COPY_BS + ncg*MMQ_FEW_Q8_1_INT4*16;
}

// mul_mat_q counts the units of all tiles in a row, n in total, its block b starts at b*n/nb. The last such place in front of end, or begin if that lies behind it
static __host__ __device__ __forceinline__ int mmq_copy_cut_before(const int end, const int begin, const int n, const int nb) {
    const unsigned int b   = (unsigned(end)*nb - 1)/n;
    const int          cut = b*n/nb;
    return cut > begin ? cut : begin;
}

enum mmq_copy_end {
    MMQ_COPY_END_NONE,
    MMQ_COPY_END_PART, // the last unit of a part, others of this tile follow
    MMQ_COPY_END_TILE, // the last unit of the tile
};

// The units of a block in the order in which they are multiplied
template <mmq_copy_mode mode>
struct mmq_copy_cursor {
    int tile;  // MMQ_COPY_CUT: of mul_mat_q
    int unit;
    int nunits;
    int left;  // MMQ_COPY_CUT: units of this block behind this one
    // MMQ_COPY_WHOLE, see mmq_ring_cursor: the part before the last one, the one before that one, ..., the first one, the last one
    int part_begin;
    int part_end;
    int last_begin;
    int first; // unit of the tile of mul_mat_q in the count over all tiles
    int n;
    int nb;

    __host__ __device__ __forceinline__ void start(const int block, const int tile_ref, const int nunits_, const int n_, const int nb_) {
        nunits = nunits_;
        n      = n_;
        nb     = nb_;
        tile   = tile_ref;
        unit   = 0;
        if constexpr (mode == MMQ_COPY_CUT) {
            const int begin = unsigned(block)*n/nb;
            left = int(unsigned(block + 1)*n/nb) - begin - 1;
            tile = begin/nunits;
            unit = begin - tile*nunits;
        } else if constexpr (mode == MMQ_COPY_WHOLE) {
            first      = tile_ref*nunits;
            part_begin = 0;
            part_end   = nunits;
            last_begin = nb > 0 ? mmq_copy_cut_before(first + nunits, first, n, nb) - first : 0;
            if (last_begin > 0) {
                part_end   = last_begin;
                part_begin = mmq_copy_cut_before(first + part_end, first, n, nb) - first;
            }
            unit = part_begin;
        }
    }

    __host__ __device__ __forceinline__ mmq_copy_end end() const {
        if (unit + 1 == nunits) {
            return MMQ_COPY_END_TILE;
        }
        if constexpr (mode == MMQ_COPY_CUT) {
            return left == 0 ? MMQ_COPY_END_PART : MMQ_COPY_END_NONE;
        } else if constexpr (mode == MMQ_COPY_WHOLE) {
            return unit + 1 == part_end ? MMQ_COPY_END_PART : MMQ_COPY_END_NONE;
        }
        return MMQ_COPY_END_NONE;
    }

    // false: this was the last one
    __host__ __device__ __forceinline__ bool next() {
        if constexpr (mode == MMQ_COPY_CUT) {
            if (left-- == 0) {
                return false;
            }
            if (++unit == nunits) {
                unit = 0;
                ++tile;
            }
            return true;
        } else {
            if (++unit == nunits) {
                return false;
            }
            if constexpr (mode == MMQ_COPY_WHOLE) {
                if (unit == part_end) {
                    if (part_begin == 0) {
                        part_begin = last_begin;
                        part_end   = nunits;
                    } else {
                        part_end   = part_begin;
                        part_begin = mmq_copy_cut_before(first + part_end, first, n, nb) - first;
                    }
                    unit = part_begin;
                }
            }
            return true;
        }
    }
};

#if defined(CP_ASYNC_AVAILABLE)

// 256 values of k: the 16 rows of this warp at x (packed, one after the other) times all columns at y (layout of the few-row MMQ, see quantize.cuh).
// The same operations for each result as in ggml_cuda_mmq_load_tiles_q4_K and ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma
// one: the last group of 8 columns has only one that counts, as with 65 rows of src1. Gate and up run at the power limit of the card, so work that nobody needs costs time
template <int NCG, bool one>
static __device__ __forceinline__ void mmq_copy_vec_dot(const char * x, const int4 * y, float (&sum)[NCG][4]) {
    typedef ggml_cuda_mma::tile<16, 8, int> tile_A;
    typedef ggml_cuda_mma::tile< 8, 8, int> tile_B;
    typedef ggml_cuda_mma::tile<16, 8, int> tile_C;

    const int g    = threadIdx.x/4;
    const int t    = threadIdx.x%4;
    const int bias = (int) __float_as_uint(MMQ_FLOW_BIAS);

    const char * const xr[2] = { x + g*MMQ_COPY_BS, x + (g + 8)*MMQ_COPY_BS };

    half2 dm[2];
    int   sc[2][2];
    int   mn[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int4 hdr = *(const int4 *) xr[r]; // the two scales of the 256 values and 12 bytes with those of the 32 values
        const int scales[3] = { hdr.y, hdr.z, hdr.w };
        const int dm_bits   = hdr.x;
        dm[r]    = *(const half2 *) &dm_bits * make_half2(1.0f, -1.0f);
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) { // 64 values
        const int q[4] = {
            ((const int *) (xr[0] + 16 + 32*j))[t], ((const int *) (xr[1] + 16 + 32*j))[t],
            ((const int *) (xr[0] + 32 + 32*j))[t], ((const int *) (xr[1] + 32 + 32*j))[t],
        };
        tile_A A[2];
        float2 dmA[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) { // 32 values
            const int s = 2*j + h;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                A[h].x[l] = (q[l] >> (4*h)) & 0x0F0F0F0F;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint8_t sc8 = sc[r][s/4] >> (8*(s % 4));
                const uint8_t  m8 = mn[r][s/4] >> (8*(s % 4));
                dmA[h][r] = __half22float2(dm[r]*make_half2(sc8, m8));
            }
        }
#pragma unroll
        for (int c = 0; c < NCG; ++c) {
            const int4 yq = y[c*MMQ_FEW_Q8_1_INT4 + j*WARP_SIZE + threadIdx.x];
            const int4 yd = y[c*MMQ_FEW_Q8_1_INT4 + 4*WARP_SIZE + 4*t + j];
            const int  dsi[2][2] = { { yd.x, yd.y }, { yd.z, yd.w } };
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_B B;
                B.x[0] = h == 0 ? yq.x : yq.z;
                B.x[1] = h == 0 ? yq.y : yq.w;
                const float2 ds[2] = { __half22float2(*(const half2 *) &dsi[h][0]), __half22float2(*(const half2 *) &dsi[h][1]) };
                tile_C C;
                mmq_flow_mma(C, A[h], B, bias);
                const bool last = one && c == NCG - 1;
                if (last && t != 0) {
                    continue;
                }
#pragma unroll
                for (int l = 0; l < 4; l += last ? 2 : 1) {
                    // the difference is exact: it is the sum of the products as a float
                    sum[c][l] += dmA[h][l/2].x*ds[l%2].x*__fadd_rn(mmq_flow_as_float(C.x[l]), -MMQ_FLOW_BIAS);
                    sum[c][l] += dmA[h][l/2].y*ds[l%2].y;
                }
            }
        }
    }
}

#endif // defined(CP_ASYNC_AVAILABLE)

// NCG: groups of 8 columns, one: see mmq_copy_vec_dot, NW: warps with 16 rows of the tile each
template <int NCG, bool one, int NW, mmq_copy_mode mode, bool has_gate>
__launch_bounds__(NW*32, mode == MMQ_COPY_CUT ? 1 : 2) // MMQ_COPY_CUT has not more blocks than the card has SMs
static __global__ void mul_mat_q4_K_copy(const mmq_copy_params a) {
#if defined(CP_ASYNC_AVAILABLE)
    static_assert(!has_gate || mode == MMQ_COPY_PLAIN, "unsupported config");
    static_assert(mode != MMQ_COPY_CUT || NW*16 == MMQ_COPY_TILE, "the blocks of mul_mat_q have its tiles");
    static_assert(MMQ_COPY_TILE % (NW*16) == 0, "a tile must lie in one of mul_mat_q");
    constexpr int NST          = MMQ_COPY_NSTAGES;
    constexpr int I            = 16*NW;
    constexpr int I_dst        = has_gate ? I/2 : I;
    constexpr int nbytes_x     = I*MMQ_COPY_BS;
    constexpr int nbytes_stage = mmq_copy_nbytes_stage(NW, NCG);
    constexpr int nthreads     = NW*WARP_SIZE;
    constexpr int n_y          = NCG*MMQ_FEW_Q8_1_INT4; // pieces of 16 bytes of src1 per stage

    extern __shared__ char data_mmq_copy[];
    const unsigned int shared0 = ggml_cuda_cvta_generic_to_shared(data_mmq_copy);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;

    int m = 0, begin = 0;
    if constexpr (!has_gate && mode != MMQ_COPY_CUT) {
        m = ggml_cuda_products_find(a.p, blockIdx.x, begin);
    }
    const int nrows = a.p.nrows[m];
    int       it    = blockIdx.x - begin; // the tile, of I_dst rows

    mmq_copy_cursor<mode> cur; // the next stage to load
    cur.start(blockIdx.x, it*I/MMQ_COPY_TILE, a.nunits, (nrows + MMQ_COPY_TILE - 1)/MMQ_COPY_TILE*a.nunits, a.nb[m]);
    if constexpr (mode == MMQ_COPY_CUT) {
        it = cur.tile;
    }

    // Weights: a warp copies its own rows. 8 lanes take the 128 bytes with the values of a row, 4 rows at a time, then 16 lanes the 16 bytes in front of them.
    // With a gate the rows 0 to 7 of each 16 are rows of up, the others of gate, as in ggml_cuda_mmq_x_row
    const char * x0 = a.p.x[m];
    const char * x1 = has_gate ? a.p.x[1] : x0;
    const auto row_of = [&](const int i, const int tile) { // the row of the matrix
        return has_gate ? tile*I_dst + 8*warp + i % 8 : tile*I_dst + 16*warp + i;
    };
    const auto load_x = [&](const int stage, const int tile, const int unit) {
        const unsigned int to = shared0 + stage*nbytes_stage + warp*16*MMQ_COPY_BS;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i   = 4*k + lane/8;
            const int row = row_of(i, tile);
            if (row < nrows) {
                cp_async_cg_16<0>(to + i*MMQ_COPY_BS + 16 + 16*(lane%8), (k < 2 ? x0 : x1) + row*a.row_bytes + unit*MMQ_COPY_BS + 16 + 16*(lane%8));
            }
        }
        if (lane < 16) {
            const int row = row_of(lane, tile);
            if (row < nrows) {
                cp_async_cg_16<0>(to + lane*MMQ_COPY_BS, (lane < 8 ? x0 : x1) + row*a.row_bytes + unit*MMQ_COPY_BS);
            }
        }
    };
    const auto load_y = [&](const int stage, const int unit) {
        const unsigned int to   = shared0 + stage*nbytes_stage + nbytes_x;
        const int          n    = a.ncg*MMQ_FEW_Q8_1_INT4; // a kernel with more groups multiplies what is in their place and does not write it
        const int4 *       from = a.y + unit*n;
#pragma unroll
        for (int l = 0; l < n_y; l += nthreads) {
            if (l + tid < n) {
                cp_async_cg_16<0>(to + 16*(l + tid), from + l + tid);
            }
        }
    };

    const auto tile_to_load = [&]() { return mode == MMQ_COPY_CUT ? cur.tile : it; };

    // the weights are constant, so the first ones can be on their way before the kernel that computes src1 has ended
    int  ends[NST]; // mmq_copy_end of the current unit and of those behind it, -1: there is none
    int  units[NST];
    bool more = true;
#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        ends [s] = -1;
        units[s] = 0;
        if (more) {
            ends [s] = cur.end();
            units[s] = cur.unit;
            load_x(s, tile_to_load(), cur.unit);
            more = cur.next();
        }
    }
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (ends[s] >= 0) {
            load_y(s, units[s]);
        }
        cp_async_commit_group();
    }

    float sum[NCG][4] = {{ 0.0f }};
    float acc[mode == MMQ_COPY_WHOLE ? NCG : 1][4] = {{ 0.0f }}; // the parts of the tile that are complete

    const auto write = [&](const int tile) {
        float * dst = a.p.dst[m];
        const int64_t stride = a.p.stride_col_dst[m];
#pragma unroll
        for (int l = 0; l < (has_gate ? 2 : 4); ++l) {
            const int row = row_of(threadIdx.x/4 + 8*(l/2), tile);
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
                const int col = 8*c + 2*(threadIdx.x%4) + l%2;
                if (row < nrows && col < a.ncols) {
                    if constexpr (has_gate) {
                        dst[col*stride + row] = sum[c][l]*ggml_cuda_op_silu_single(sum[c][l + 2]);
                    } else if constexpr (mode == MMQ_COPY_WHOLE) {
                        dst[col*stride + row] = cur.last_begin > 0 ? sum[c][l] + acc[c][l] : sum[c][l];
                    } else {
                        dst[col*stride + row] = sum[c][l];
                    }
                }
            }
        }
    };

    for (int stage = 0; ; stage = (stage + 1) % NST) {
        ends[NST - 1] = -1;
        if (more) {
            const int next = (stage + NST - 1) % NST;
            ends[NST - 1] = cur.end();
            load_x(next, tile_to_load(), cur.unit);
            load_y(next, cur.unit);
            more = cur.next();
        }
        cp_async_commit_group();
        cp_async_wait_group<NST - 1>();
        __syncthreads(); // all threads copy the rows of src1

        const char * xs = data_mmq_copy + stage*nbytes_stage;
        mmq_copy_vec_dot<NCG, one>(xs + warp*16*MMQ_COPY_BS, (const int4 *) (xs + nbytes_x), sum);

        const int  end  = ends[0];
        const bool last = ends[1] < 0;
#pragma unroll
        for (int s = 0; s < NST - 1; ++s) {
            ends[s] = ends[s + 1];
        }
        if (end == MMQ_COPY_END_TILE) {
            if (last) {
                ggml_cuda_pdl_lc();
            }
            write(it);
            ++it;
        } else if (end == MMQ_COPY_END_PART) {
            if constexpr (mode == MMQ_COPY_WHOLE) {
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[c][l] += sum[c][l];
                    }
                }
            } else if constexpr (mode == MMQ_COPY_CUT) {
                float * tmp = a.tmp + int64_t(blockIdx.x)*a.ncols*I;
#pragma unroll
                for (int c = 0; c < NCG; ++c) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int col = 8*c + 2*(threadIdx.x%4) + l%2;
                        if (col < a.ncols) {
                            tmp[col*I + 16*warp + threadIdx.x/4 + 8*(l/2)] = sum[c][l];
                        }
                    }
                }
            }
        }
        if (last) {
            break;
        }
        if (mode != MMQ_COPY_PLAIN && end != MMQ_COPY_END_NONE) {
#pragma unroll
            for (int c = 0; c < NCG; ++c) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[c][l] = 0.0f;
                }
            }
        }
        __syncthreads(); // the next copies go into this stage
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// MMQ_COPY_CUT: dst holds the last part of the tiles that have more than one, add the others as mul_mat_q_stream_k_fixup does: (p[n-1] + p[n-2]) + ... + p[0].
// All of them are asked for at once. blockIdx.x: tiles of 128 rows, a thread for each row. blockIdx.y: MMQ_COPY_ADD_COLS columns
static constexpr int MMQ_COPY_ADD_COLS  = 4;
static constexpr int MMQ_COPY_MAX_PARTS = 6; // in front of the last one

static __global__ void mmq_copy_add_parts(float * dst, const float * tmp, const int nrows, const int ncols, const int stride_col_dst, const int nunits, const int nb) {
    const int first = blockIdx.x*nunits;
    const int n     = (nrows + MMQ_COPY_TILE - 1)/MMQ_COPY_TILE*nunits;
    const int row   = blockIdx.x*MMQ_COPY_TILE + threadIdx.x;

    // the blocks whose last unit is in this tile, but not at its end: they start at the cuts in front of the last one
    int parts[MMQ_COPY_MAX_PARTS];
    int n_parts = 0;
    int cut     = mmq_copy_cut_before(first + nunits, first, n, nb);
#pragma unroll
    for (int k = 0; k < MMQ_COPY_MAX_PARTS; ++k) {
        if (cut > first) {
            // the block that ends at this cut: the last one that starts in front of it
            parts[k] = (unsigned(cut)*nb - 1)/n;
            n_parts  = k + 1;
            cut      = mmq_copy_cut_before(cut, first, n, nb);
        }
    }

    ggml_cuda_pdl_sync();
    if (row >= nrows || n_parts == 0) {
        return;
    }
    float d[MMQ_COPY_ADD_COLS];
    float p[MMQ_COPY_ADD_COLS][MMQ_COPY_MAX_PARTS];
#pragma unroll
    for (int c = 0; c < MMQ_COPY_ADD_COLS; ++c) {
        const int col = blockIdx.y*MMQ_COPY_ADD_COLS + c;
        if (col < ncols) {
            d[c] = dst[int64_t(col)*stride_col_dst + row];
#pragma unroll
            for (int k = 0; k < MMQ_COPY_MAX_PARTS; ++k) {
                if (k < n_parts) {
                    p[c][k] = tmp[(int64_t(parts[k])*ncols + col)*MMQ_COPY_TILE + threadIdx.x];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MMQ_COPY_ADD_COLS; ++c) {
        const int col = blockIdx.y*MMQ_COPY_ADD_COLS + c;
        if (col < ncols) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < MMQ_COPY_MAX_PARTS; ++k) {
                if (k < n_parts) {
                    acc += p[c][k];
                }
            }
            dst[int64_t(col)*stride_col_dst + row] = d[c] + acc;
        }
    }
}
