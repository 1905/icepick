#include "mmq-nv8.cuh"

#include "common-launch.cuh"
#include "cp-async.cuh"
#include "fusion.cuh"
#include "mma.cuh"
#include "mmq.cuh"
#include "mmq-q4-flow.cuh"
#include "quantize.cuh"
#include "../ggml-icepick.h"

using namespace ggml_cuda_mma;

// nv8-flow: mul_mat_q<GGML_TYPE_NVFP4, 128, false, GGML_PREC_Q8> and its second job mul_mat_q_stream_k_fixup, for the prompt blocks of Muse Glimmer.
// Each block of threads has the same part of k as there and adds in the same order, so the bits are the same. What is different:
// - mul_mat_q loads 256 values of k, multiplies, loads. Here one stage of 128 values is copied with cp.async while the one before it is multiplied.
// - The weights stay in shared memory as they are in the file, and each warp has 16 rows and all columns: a weight becomes an int8 once per tile.
// - An integer sum of the tensor cores became a float with a conversion at half speed. Here it starts at the bits of 12582912.0f as in
//   mmq-flow-kernel.cuh, so it already is a float: 4 instructions per result of 32 values of k and not 7.
//   |sum| <= 16*12*127 and a scale has 4 bits, so both products are exact, and the only roundings are those of their sum and of the last fma, as before.
// - Queries, keys, values and gate read the same rows: these are converted once, and the four matrices are one launch and one second job.
// nv8-rows: the same for 25 to 128 rows of src1. A step of Muse Glimmer that checks 64 copied tokens has 65. With one column of tiles mul_mat_q cuts k at the
// same places for any width of a tile, so the bits are the same here too. Only the columns that are there are multiplied. Switch it off with ICEPICK_OFF=nv8-rows

static constexpr int NV8_TILE     = 128;                    // rows and columns
static constexpr int NV8_NWARPS   = 8;
static constexpr int NV8_K        = QK8_1_MMQ;              // values of k per stage
static constexpr int NV8_STRIDE_X = 80;                     // 2 block_nvfp4, from the 16 byte boundary before them
static constexpr int NV8_STRIDE_Y = sizeof(block_q8_1_mmq); // the scales of the 4 blocks of 32 values and the values of a column
static constexpr int NV8_NSTEP    = 256;                    // mul_mat_q cuts k at multiples of this
static constexpr int NV8_NBYTES_STAGE = NV8_TILE*(NV8_STRIDE_X + NV8_STRIDE_Y);

static_assert(2*sizeof(block_nvfp4) + 8 == NV8_STRIDE_X && NV8_K == 2*QK_NVFP4, "a row of a stage starts at a multiple of 16 bytes or 8 bytes behind it");
static_assert(NV8_STRIDE_Y == 144, "bad column");

struct mmq_nv8_params {
    ggml_cuda_products m;  // the matrices, end: blocks of threads
    const char * y;        // block_q8_1_mmq
    float      * tmp;      // the sums of a tile that another block finishes, NV8_TILE x NV8_TILE per block. nullptr: no tile is cut
    int64_t row_bytes;
    int     nstages;       // per row
    int     ncols;
    int     ntj;           // columns of tiles
};

// the part of k of a block, as in mul_mat_q: from a stage of a tile to a stage of another, both start a step of NV8_NSTEP values
struct mmq_nv8_part {
    int tile0, stage0, tile1, stage1;

    __device__ __forceinline__ void set(const mmq_nv8_params & p, const int nti, const int block, const int nblocks) {
        const int     nblocks_row = p.nstages*(NV8_K/QK_NVFP4);
        const int64_t nblocks_all = int64_t(nti*p.ntj)*nblocks_row;
        const int     kb0         = int64_t(block    )*nblocks_all / nblocks;
        const int     kb1         = int64_t(block + 1)*nblocks_all / nblocks;
        tile0  = kb0 / nblocks_row;
        tile1  = kb1 / nblocks_row;
        stage0 = (kb0 - tile0*nblocks_row)/(NV8_NSTEP/QK_NVFP4)*(NV8_NSTEP/NV8_K);
        stage1 = (kb1 - tile1*nblocks_row)/(NV8_NSTEP/QK_NVFP4)*(NV8_NSTEP/NV8_K);
    }
    __device__ __forceinline__ int nstages(const int nstages_row) const {
        return (tile1 - tile0)*nstages_row + stage1 - stage0;
    }
};

// The instruction and not __byte_perm, which ignores the high bit of a selector: with it a byte becomes 8 copies of its own high bit
static __device__ __forceinline__ unsigned int nv8_prmt(const unsigned int lo, const unsigned int hi, const unsigned int sel) {
    unsigned int ret;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(ret) : "r"(lo), "r"(hi), "r"(sel));
    return ret;
}

// 4 values of 4 bits, the low nibbles of the bytes of w, as int8: the positive ones minus the negative ones. A nibble with the high bit gives 0 in pos,
// because all bytes of the table are positive
static __device__ __forceinline__ int nv8_e2m1_x4(const unsigned int w) {
    const unsigned int v   = w & 0x0F0F0F0F;
    const unsigned int sel = __byte_perm(v | (v >> 4), 0, 0x4420);
    const unsigned int pos = nv8_prmt(0x03020100, 0x0C080604, sel);
    const unsigned int neg = nv8_prmt(0x03020100, 0x0C080604, sel ^ 0x8888);
    return (int) ((pos + 0x80808080u - neg) ^ 0x80808080u);
}

// ggml_cuda_ue4m3_to_fp32 without a conversion: the bits of the code are the exponent and the mantissa of a float that is 2^119 times too small.
// The instruction without .ftz because the codes 1 to 7 are subnormal in both formats. As there, the codes of NaN give 0
static __device__ __forceinline__ float nv8_scale(const unsigned char code) {
    const unsigned int c = code & 0x7F;
    float ret;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(ret) : "f"(__uint_as_float((c == 0x7F ? 0 : c) << 20)), "f"(6.6461399789245794e35f)); // 2^119
    return ret;
}

// D = A*B + the bits of bias
static __device__ __forceinline__ void nv8_mma(tile<16, 8, int> & D, const int (&A)[2], const int B, const int bias) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
        : "=r"(D.x[0]), "=r"(D.x[1]), "=r"(D.x[2]), "=r"(D.x[3]) : "r"(A[0]), "r"(A[1]), "r"(B), "r"(bias));
}

// NJ: groups of 8 columns of a tile that are multiplied, the others are only loaded
template <int NJ>
__launch_bounds__(NV8_NWARPS*32, 1)
static __global__ void mul_mat_nv8_flow(const mmq_nv8_params p) {
#ifdef CP_ASYNC_AVAILABLE
    typedef tile<16, 8, int> tile_C;
    constexpr float BIAS = 12582912.0f;                             // 1.5*2^23, one unit is 1
    static_assert(NV8_NWARPS*tile_C::I == NV8_TILE && NJ*tile_C::J <= NV8_TILE, "bad distribution of the tile"); // a warp has 16 rows and all columns
    constexpr int   lines        = NV8_TILE/(NV8_NWARPS/2);         // rows or columns that a warp copies
    constexpr int   ncopies_x    = lines*NV8_STRIDE_X/16/WARP_SIZE; // pieces of 16 bytes per thread
    constexpr int   ncopies_y    = lines*NV8_STRIDE_Y/16/WARP_SIZE;
    static_assert(ncopies_x*WARP_SIZE*16 == lines*NV8_STRIDE_X && ncopies_y*WARP_SIZE*16 == lines*NV8_STRIDE_Y, "bad distribution of the copies");

    extern __shared__ char data_nv8[];

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int t      = lane % 4;
    const int shift  = (t & 2)*2;
    const int i_warp = warp*tile_C::I;
    const int bias   = (int) __float_as_uint(BIAS);

    int begin;
    const int     im             = ggml_cuda_products_find(p.m, blockIdx.x, begin);
    const char *  x_all          = p.m.x[im];
    float *       dst            = p.m.dst[im];
    const int     stride_col_dst = p.m.stride_col_dst[im];
    mmq_nv8_part  part;
    part.set(p, p.m.nrows[im]/NV8_TILE, blockIdx.x - begin, p.m.end[im] - begin);
    int nleft = part.nstages(p.nstages);

    // the copies: pieces next to each other for the threads of a warp
    const bool         copies_x = warp < NV8_NWARPS/2;
    const int          line0    = (warp % (NV8_NWARPS/2))*lines;
    const unsigned int shared0  = ggml_cuda_cvta_generic_to_shared(data_nv8);
    int          off_x[ncopies_x];
    unsigned int dst_x[ncopies_x];
#pragma unroll
    for (int l = 0; l < ncopies_x; ++l) {
        const int piece = l*WARP_SIZE + lane;
        const int row   = line0 + piece/(NV8_STRIDE_X/16);
        off_x[l] = row*(int) p.row_bytes + 16*(piece % (NV8_STRIDE_X/16));
        dst_x[l] = shared0 + line0*NV8_STRIDE_X + 16*piece;
    }
    const unsigned int dst_y = shared0 + NV8_TILE*NV8_STRIDE_X + line0*NV8_STRIDE_Y + 16*lane;

    const auto load_stage = [&](const int buf, const int row, const int col, const int stage) {
        const unsigned int b = buf*NV8_NBYTES_STAGE;
        if (copies_x) {
            const char * x = x_all + int64_t(row*NV8_TILE)*p.row_bytes + stage*int(2*sizeof(block_nvfp4)) - (stage % 2)*8;
#pragma unroll
            for (int l = 0; l < ncopies_x; ++l) {
                cp_async_cg_16<0>(dst_x[l] + b, x + off_x[l]);
            }
        } else {
            // whole tiles as in mul_mat_q: src1 has room behind its end, and columns that are not there are not written
            const char * y = p.y + (int64_t(stage)*p.ncols + col*NV8_TILE + line0)*NV8_STRIDE_Y + 16*lane;
#pragma unroll
            for (int l = 0; l < ncopies_y; ++l) {
                cp_async_cg_16<0>(dst_y + b + 16*WARP_SIZE*l, y + 16*WARP_SIZE*l);
            }
        }
    };

    float sum[NJ][tile_C::ne] = {{0.0f}};

    int row   = part.tile0 / p.ntj;
    int col   = part.tile0 % p.ntj;
    int stage = part.stage0;

    ggml_cuda_pdl_sync();
    if (nleft <= 0) {
        return;
    }
    const float x_scale = p.m.scale[im] ? *p.m.scale[im] : 1.0f;
    load_stage(0, row, col, stage);
    cp_async_commit_group();

    for (int buf = 0; ; buf ^= 1) {
        const bool last     = stage + 1 == p.nstages; // of this tile
        const bool has_next = --nleft > 0;
        const int  next_stage = last ? 0 : stage + 1;
        int next_row = row;
        int next_col = col;
        if (last && ++next_col == p.ntj) {
            next_col = 0;
            ++next_row;
        }
        if (has_next) {
            load_stage(buf ^ 1, next_row, next_col, next_stage);
        }
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();

        const char * xs = data_nv8 + buf*NV8_NBYTES_STAGE + (i_warp + lane/4)*NV8_STRIDE_X + (stage % 2)*8;
        const char * ys = data_nv8 + buf*NV8_NBYTES_STAGE + NV8_TILE*NV8_STRIDE_X;

        // 32 values of k, 2 groups of 16 with a scale of the weights each
#pragma unroll
        for (int b = 0; b < NV8_K/QK8_1; ++b) {
            int   A [2][2]; // group, row
            float dA[2][2];
            float mA[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const char * block = xs + 8*r*NV8_STRIDE_X + b/2*sizeof(block_nvfp4);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sub = 2*(b % 2) + h;
                    A [h][r] = nv8_e2m1_x4(((const unsigned int *) (block + 4 + 8*sub))[t & 1] >> shift);
                    dA[h][r] = nv8_scale(((const unsigned char *) block)[sub]);
                }
                mA[r] = -BIAS*dA[0][r];
            }
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
                const char * yj = ys + jn*tile_C::J*NV8_STRIDE_Y;
                tile<8, 8, int> B;
                load_generic(B, (const int *) yj + 4 + b*QI8_1, NV8_STRIDE_Y/int(sizeof(int)));
                float dB[tile_C::ne/2];
#pragma unroll
                for (int l = 0; l < tile_C::ne/2; ++l) {
                    dB[l] = ((const float *) yj)[tile_C::get_j(l)*(NV8_STRIDE_Y/int(sizeof(float))) + b];
                }
                tile_C C0;
                tile_C C1;
                nv8_mma(C0, A[0], B.x[0], bias);
                nv8_mma(C1, A[1], B.x[1], bias);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    const float s0 = fmaf(__uint_as_float((unsigned) C0.x[l]), dA[0][l/2], mA[l/2]);
                    const float s1 = __fadd_rn(__uint_as_float((unsigned) C1.x[l]), -BIAS);
                    sum[jn][l] = fmaf(fmaf(s1, dA[1][l/2], s0), dB[l%2], sum[jn][l]);
                }
            }
        }

        if (last || !has_next) {
            static_assert(tile_C::ne == 4, "two rows of two columns, 8 rows apart");
            const int j   = tile_C::get_j(0);
            const int d   = last ? stride_col_dst : NV8_TILE;
            float *   out = last ? dst + (int64_t(col)*NV8_TILE + j)*d + row*NV8_TILE : p.tmp + (int64_t(blockIdx.x)*NV8_TILE + j)*d;
            out += i_warp + tile_C::get_i(0);
            const int ncols_tile = last ? min(p.ncols - col*NV8_TILE, NV8_TILE) : NV8_TILE;
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (j + jn*tile_C::J + c < ncols_tile) {
                        float * o = out + int64_t(jn*tile_C::J + c)*d;
                        // not in one fma with the sum of the second job: mul_mat_q rounds here too
                        o[0] = __fmul_rn(sum[jn][    c], x_scale);
                        o[8] = __fmul_rn(sum[jn][2 + c], x_scale);
                    }
                    sum[jn][    c] = 0.0f;
                    sum[jn][2 + c] = 0.0f;
                }
            }
        }

        if (!has_next) {
            break;
        }
        __syncthreads(); // the next copies overwrite this stage
        row   = next_row;
        col   = next_col;
        stage = next_stage;
    }
#else
    GGML_UNUSED_VARS(p);
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// mul_mat_q_stream_k_fixup: the block with the end of a tile adds the sums of the blocks before it, from the last one to the first one
static constexpr int NV8_NTHREADS_JOIN = 256;
__launch_bounds__(NV8_NTHREADS_JOIN, 1)
static __global__ void mul_mat_nv8_join(const mmq_nv8_params p) {
    int begin;
    const int    im      = ggml_cuda_products_find(p.m, blockIdx.x, begin);
    const int    nti     = p.m.nrows[im]/NV8_TILE;
    const int    nblocks = p.m.end[im] - begin;
    const int    block   = blockIdx.x - begin;
    mmq_nv8_part part;
    part.set(p, nti, block, nblocks);
    // no stage, its first tile is its own from the beginning, or another block has the end of it
    const bool none = part.nstages(p.nstages) == 0 || part.stage0 == 0 || part.tile0 == part.tile1;

    ggml_cuda_pdl_sync();
    if (none) {
        return;
    }
    constexpr int nper = NV8_TILE*NV8_TILE/NV8_NTHREADS_JOIN; // values per thread
    static_assert(NV8_NTHREADS_JOIN % NV8_TILE == 0, "bad number of threads");
    const int i = threadIdx.x % NV8_TILE;
    const int j = threadIdx.x / NV8_TILE;
    const int n = min(nper, (min(p.ncols, NV8_TILE) - j + NV8_NTHREADS_JOIN/NV8_TILE - 1)/(NV8_NTHREADS_JOIN/NV8_TILE)); // with few columns only these have a sum
    float sum[nper] = {0.0f};
    for (int b = block - 1; b >= 0; --b) {
        mmq_nv8_part other;
        other.set(p, nti, b, nblocks);
        if (other.nstages(p.nstages) == 0) {
            continue;
        }
        const float * tmp = p.tmp + int64_t(begin + b)*(NV8_TILE*NV8_TILE) + i;
#pragma unroll
        for (int l = 0; l < nper; ++l) {
            if (l < n) {
                sum[l] += tmp[(j + l*(NV8_NTHREADS_JOIN/NV8_TILE))*NV8_TILE];
            }
        }
        if (other.stage0 == 0 || other.tile0 < part.tile0) {
            break;
        }
    }
    const int col = (part.tile0 % p.ntj)*NV8_TILE;
    float * dst = p.m.dst[im] + (part.tile0 / p.ntj)*NV8_TILE + i;
#pragma unroll
    for (int l = 0; l < nper; ++l) {
        const int64_t c = col + j + l*(NV8_NTHREADS_JOIN/NV8_TILE);
        if (c < p.ncols) {
            dst[c*p.m.stride_col_dst[im]] += sum[l];
        }
    }
}

// ggml_cuda_mmq_get_J_best takes the narrowest tile that has the fewest tiles, and mul_mat_q cuts k at other places for other tiles
static bool nv8_tile_is_128(const int64_t ncols) {
    return (ncols + 111)/112 > (ncols + 127)/128;
}

// nv8-rows
static bool nv8_is_mid(const int64_t ncols) {
    static const bool off = icepick_off("nv8-rows");
    return !off && ncols >= 25 && ncols <= NV8_TILE;
}

bool ggml_cuda_nv8_supported(const ggml_tensor * mm) {
    static const bool off = icepick_off("nv8-flow");
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (off || dev.cc != GGML_CUDA_CC_BLACKWELL || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_NVFP4) {
        return false;
    }
    const ggml_tensor * w     = mm->src[0];
    const ggml_tensor * x     = mm->src[1];
    const ggml_tensor * scale = ggml_get_src_scale(mm, 0);
    return ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(mm, 1), dev.cc) == GGML_PREC_Q8 && ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 &&
        mm->type == GGML_TYPE_F32 && ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE && (scale == nullptr || (scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1)) &&
        ggml_get_src_scale(mm, 1) == nullptr && (nv8_is_mid(x->ne[1]) || (x->ne[1] >= 256 && nv8_tile_is_128(x->ne[1]))) && x->ne[1] < (1 << 20) &&
        w->ne[1] % NV8_TILE == 0 && w->ne[1] < (1 << 20) && w->ne[0] % NV8_NSTEP == 0 && w->ne[0] == x->ne[0] && w->ne[0] < (1 << 16) && w->nb[1] % 16 == 0 &&
        ggml_cuda_is_aligned(w, 16) && ggml_cuda_is_aligned(x, 16) && mm->nb[1]/sizeof(float) < (1 << 24);
}

// a function for each kernel: the limit of the shared memory is set once for each
template <int NJ>
static void nv8_launch(const mmq_nv8_params & p, const int nblocks, cudaStream_t stream) {
    const int nbytes_shared = 2*NV8_NBYTES_STAGE;
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_nv8_flow<NJ>, nbytes_shared);
    ggml_cuda_kernel_launch(mul_mat_nv8_flow<NJ>, ggml_cuda_kernel_launch_params(dim3(nblocks), dim3(WARP_SIZE, NV8_NWARPS), nbytes_shared, stream), p);
}

void ggml_cuda_op_mul_mat_nv8(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    if (ggml_cuda_op_mul_mat_nv_int8(ctx, nodes, n)) {
        return;
    }
    const ggml_tensor * w0     = nodes[0]->src[0];
    const ggml_tensor * src1   = nodes[0]->src[1];
    const int           nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t       ne0    = src1->ne[0];
    const int64_t       ncols  = src1->ne[1];
    const size_t        nbytes = ggml_cuda_mmq_share_nbytes(ncols, ne0);
    cudaStream_t        stream = ctx.stream();

    // [TAG_CONVERT_SCRATCH]
    ggml_cuda_pool_alloc<char> own(ctx.pool());
    const void * rows = ggml_cuda_convert_lookup(ctx, src1, ggml_cuda_type_mmq_d4(ne0));
    if (rows == nullptr) {
        void * to = ggml_cuda_convert_claim(ctx, src1, ggml_cuda_type_mmq_d4(ne0), nbytes);
        if (to == nullptr) {
            to = own.alloc(nbytes);
        }
        quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, to, w0->type, ne0, src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), ne0, ncols, 1, 1, stream);
        CUDA_CHECK(cudaGetLastError());
        rows = to;
    }

    mmq_nv8_params p = {};
    p.y         = (const char *) rows;
    p.row_bytes = w0->nb[1];
    p.nstages   = ne0/NV8_K;
    p.ncols     = ncols;
    p.ntj       = (ncols + NV8_TILE - 1)/NV8_TILE;

    // the number of blocks of each matrix as in launch_mul_mat_q_impl
    int  nblocks  = 0;
    bool has_cuts = false;
    for (int k = 0; k < MUSE_MAX_PRODUCTS; ++k) {
        if (k < n) {
            const ggml_tensor * w = nodes[k]->src[0];
            const ggml_tensor * scale = ggml_get_src_scale(nodes[k], 0);
            GGML_ASSERT(w->nb[1] == w0->nb[1] && nodes[k]->src[1] == src1);
            p.m.x[k]              = (const char  *) w->data;
            p.m.scale[k]          = scale ? (const float *) scale->data : nullptr;
            p.m.dst[k]            = (float *) nodes[k]->data;
            p.m.nrows[k]          = (int) w->ne[1];
            p.m.stride_col_dst[k] = (int) (nodes[k]->nb[1]/sizeof(float));
            const int64_t ntiles     = w->ne[1]/NV8_TILE*p.ntj;
            const int64_t nwaves     = (ntiles + nsm - 1)/nsm;
            const int64_t efficiency = 100*ntiles/(nsm*nwaves);
            const int64_t nb         = efficiency >= 90 ? ntiles : std::min<int64_t>(nsm, ntiles*(ne0/NV8_NSTEP));
            GGML_ASSERT(ntiles*(ne0/QK_NVFP4) < (1 << 30));
            has_cuts = has_cuts || ntiles % nb != 0;
            nblocks += (int) nb;
        }
        p.m.end[k] = nblocks;
    }
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (has_cuts) {
        p.tmp = tmp.alloc(size_t(nblocks)*NV8_TILE*NV8_TILE);
    }

    ncols <= 40 ? nv8_launch<5>(p, nblocks, stream) : ncols <= 72 ? nv8_launch<9>(p, nblocks, stream) : nv8_launch<16>(p, nblocks, stream);
    if (has_cuts) {
        ggml_cuda_kernel_launch(mul_mat_nv8_join, ggml_cuda_kernel_launch_params(dim3(nblocks), dim3(NV8_NTHREADS_JOIN), 0, stream), p);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: nv8-flow: prompt blocks times NVFP4 weights with 8-bit inputs\n");
    }
    static bool logged_mid = false;
    if (!logged_mid && nv8_is_mid(ncols)) {
        logged_mid = true;
        GGML_LOG_INFO("icepick: nv8-rows: the same for 25 to %d rows\n", NV8_TILE);
    }
}
