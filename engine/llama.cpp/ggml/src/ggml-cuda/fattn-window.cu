// look-window: the look back of a prompt block of Muse Glimmer. 39 of its 52 layers see 2,048 tokens, but their cache has 3,072 cells: room for the window and for a block of
// 1,024 tokens. So a third of the cells is hidden from every group of 8 tokens, and flash_attn_ext_f16 works through them like through the others.
// A step of 64 hidden cells adds zeros to every sum, so it can be left out, and all bits stay the same. What stays is where the work is cut (see fattn-balanced-kernel.cuh, whose
// plan is used here too): each piece between two cuts is computed as before, only without its hidden steps, and the blocks take the longest pieces first.
// ICEPICK_OFF=look-window. qwen4exp has 256 values per head and never gets here
#include "fattn-balanced-kernel.cuh"

#include "../ggml-icepick.h"
#include "icepick-cards.cuh"

static constexpr int FATTN_WIN_D      = 128;
static constexpr int FATTN_WIN_NCOLS1 = 8;
static constexpr int FATTN_WIN_NCOLS2 = 8;
static constexpr int FATTN_WIN_STEPS  = 64; // a bit for each step of the cache

struct fattn_win_params {
    const float2   * Q;
    const half2    * K;
    const half2    * V;
    const half     * mask;
    const uint64_t * visible;  // for each group of 8 tokens
    float          * dst;
    float2         * dst_meta;
    fattn_bal_plan * plan;

    float scale;
    uint3 ne01;                // tokens
    int   ne02;                // heads
    int   ne11;                // cells
    int   gqa_ratio;
    int   iter_z_gqa;
    int   iter_j;              // groups of 8 tokens
    int   iter_k;              // steps of the cache
    int   n_tiles;
    int   n_blocks;            // of flash_attn_ext_f16
    int   n_sms;

    int s01, s02, s11, s12, s21, s22, s31;
};

// a piece as flash_attn_ext_f16 cuts it, see fattn_bal_range
struct fattn_win_range {
    int      tile;
    int      kb0_start;
    int      kb0_stop;
    int      kb0_rot;
    uint64_t visible;

    __device__ __forceinline__ void set(const fattn_win_params & p, const fattn_bal_piece & piece) {
        const int64_t total    = int64_t(p.iter_k)*p.n_tiles;
        const int     kbc0     = int64_t(piece.block + 0)*total / p.n_blocks;
        const int     kbc_stop = int64_t(piece.block + 1)*total / p.n_blocks;
        tile      = piece.kbc / p.iter_k;
        kb0_start = piece.kbc % p.iter_k;
        kb0_stop  = min(p.iter_k, kb0_start + kbc_stop - piece.kbc);
        int kbc_tile = kbc0;
        if (kb0_start != 0) {
            const int64_t b_first = ((piece.kbc - kb0_start + 1)*int64_t(p.n_blocks) - 1) / total;
            kbc_tile = b_first*total / p.n_blocks;
        }
        kb0_rot = (piece.kbc - kbc_tile) % p.iter_k;
        visible = p.visible[tile % p.iter_j];
    }

    __device__ __forceinline__ int live(const int iter_k) const {
        return max(1, __popcll(fattn_window_blocks(visible, iter_k, kb0_rot, kb0_stop - kb0_start)));
    }
};

// one block for each group of 8 tokens
__launch_bounds__(256, 1)
static __global__ void flash_attn_window_visible(const half * mask, uint64_t * visible, const int n_cells, const int n_tokens, const int step, const int64_t s_row) {
    constexpr int n_vals = sizeof(int4)/sizeof(half);
    if (threadIdx.x < 2) {
        fattn_bal_shared[threadIdx.x] = 0;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();
    uint64_t bits = 0;
#pragma unroll 1
    for (int i = threadIdx.x; i < n_cells/n_vals; i += blockDim.x) {
        int seen = 0;
#pragma unroll
        for (int j = 0; j < FATTN_WIN_NCOLS1; ++j) {
            const int row = blockIdx.x*FATTN_WIN_NCOLS1 + j;
            if (row < n_tokens) {
                const int4 v = ((const int4 *) (mask + row*s_row))[i];
                // F16: infinity is 0x7C00 without the sign
                seen |= ((v.x & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.y & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.z & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.w & 0x7FFF7FFF) ^ 0x7C007C00);
            }
        }
        bits |= seen != 0 ? uint64_t(1) << (i*n_vals/step) : 0;
    }
    atomicOr(&fattn_bal_shared[0], int(uint32_t(bits)));
    atomicOr(&fattn_bal_shared[1], int(uint32_t(bits >> 32)));
    __syncthreads();
    if (threadIdx.x == 0) {
        visible[blockIdx.x] = uint64_t(uint32_t(fattn_bal_shared[0])) | uint64_t(uint32_t(fattn_bal_shared[1])) << 32;
    }
}

// as flash_attn_balance_plan
static __global__ void flash_attn_window_plan(const fattn_win_params p, const int per_block) {
    const int tid = threadIdx.x;
    int * count   = fattn_bal_shared;
    if (tid <= p.iter_k) {
        count[tid] = 0;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    const int64_t total    = int64_t(p.iter_k)*p.n_tiles;
    const int     block    = tid / per_block;
    const int     kbc0     = int64_t(block + 0)*total / p.n_blocks;
    const int     kbc_stop = int64_t(block + 1)*total / p.n_blocks;
    fattn_bal_piece piece  = { block, tid % per_block == 0 ? kbc0 : (kbc0/p.iter_k + tid % per_block)*p.iter_k };
    const bool valid = block < p.n_blocks && piece.kbc < kbc_stop;
    int bin = 0;
    if (valid) {
        fattn_win_range range;
        range.set(p, piece);
        bin = p.iter_k - range.live(p.iter_k);
        atomicAdd(&count[1 + bin], 1);
    }
    __syncthreads();
    for (int d = 1; d <= p.iter_k; d *= 2) {
        const int before = tid >= d && tid <= p.iter_k ? count[tid - d] : 0;
        __syncthreads();
        if (tid <= p.iter_k) {
            count[tid] += before;
        }
        __syncthreads();
    }
    const int n_pieces = count[p.iter_k];
    __syncthreads();
    if (valid) {
        p.plan->pieces[atomicAdd(&count[bin], 1)] = piece;
    }
    for (int i = tid; i < FATTN_BAL_MAX_PIECES; i += blockDim.x) {
        p.plan->taken[i] = 0;
    }
    for (int i = tid; i < FATTN_BAL_MAX_SMS; i += blockDim.x) {
        p.plan->sm_count[i] = 0;
        p.plan->sm_rank [i] = 0;
    }
    if (tid == 0) {
        const int n_pairs = min(p.n_sms, n_pieces/2);
        p.plan->n_pieces = n_pieces;
        p.plan->n_pairs  = n_pairs;
        p.plan->next     = 2*n_pairs;
        p.plan->first    = 0;
    }
}

template <bool needs_fixup, bool is_fixup, int sums>
static __device__ __forceinline__ void fattn_win_compute(const fattn_win_params & p, const fattn_win_range & range, const int block) {
    constexpr int D = FATTN_WIN_D, ncols1 = FATTN_WIN_NCOLS1, ncols2 = FATTN_WIN_NCOLS2;
    constexpr int nwarps = ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2)/WARP_SIZE;
    using T_KV = decltype(ggml_cuda_fattn_kv_dtype<GGML_TYPE_F16>());

    // as in flash_attn_ext_f16 with one sequence
    const int jt     = range.tile % p.iter_j;
    const int zt_gqa = range.tile / p.iter_j % p.iter_z_gqa;
    const int z_KV   = range.tile / (p.iter_j*p.iter_z_gqa);
    const int zt_Q   = z_KV*p.gqa_ratio + zt_gqa*ncols2;

    flash_attn_ext_f16_process_tile<D, D, ncols1, ncols2, nwarps, false, false, false, false, needs_fixup, is_fixup, T_KV, T_KV, true, sums>(
        p.Q + p.s02*zt_Q, p.K + p.s12*z_KV, p.V + p.s22*z_KV, p.mask, nullptr, nullptr, ((float2 *) p.dst) + zt_Q*(D/2), p.dst_meta, p.scale, 1.0f, 0.0f,
        p.ne01, p.ne02, p.gqa_ratio, p.ne11, p.s01, p.s02, p.s11, p.s21, p.s31, fattn_bias_indexed{nullptr, nullptr, 0, 0, 0, make_uint3(0, 0, 0)}, jt, zt_gqa,
        range.kb0_rot, range.kb0_rot + range.kb0_stop - range.kb0_start, p.iter_k, block, p.n_blocks, range.visible);
}

// as flash_attn_ext_f16_balanced
template <int sums>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(FATTN_WIN_D, FATTN_WIN_D, 64), ggml_cuda_fattn_mma_get_occupancy(FATTN_WIN_D, FATTN_WIN_D, 64))
static __global__ void flash_attn_ext_f16_window(const fattn_win_params p) {
    ggml_cuda_pdl_sync();
    constexpr int nthreads = ggml_cuda_fattn_mma_get_nthreads(FATTN_WIN_D, FATTN_WIN_D, 64);
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;

    bool in_order = true;
    for (int n_done = 0; !FATTN_BAL_STOP(n_done); ++n_done) {
        int i = -1;
        __syncthreads(); // the shared memory of the piece before is free
        if (in_order) {
            if (tid == 0) {
                fattn_bal_shared[0] = fattn_bal_next(p.plan, n_done == 0);
            }
            __syncthreads();
            i = fattn_bal_shared[0];
            __syncthreads();
            in_order = i >= 0;
        }
        if (!in_order) {
            i = fattn_bal_left_over(p.plan, tid, nthreads);
            if (i < 0) {
                break;
            }
        }

        const fattn_bal_piece piece = p.plan->pieces[i];
        fattn_win_range range;
        range.set(p, piece);
        if (range.kb0_stop != p.iter_k) {
            fattn_win_compute<false, true,  sums>(p, range, piece.block); // others have the end of the tile
        } else if (range.kb0_start == 0) {
            fattn_win_compute<false, false, sums>(p, range, piece.block); // the whole tile
        } else {
            fattn_win_compute<true,  false, sums>(p, range, piece.block); // others have the beginning
        }
    }
}

bool ggml_cuda_flash_attn_ext_window(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * old_kernel, const int nthreads, const size_t nbytes_shared, const int nbatch_fa, const int sums) {
    static const bool off = icepick_off("look-window");

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int device = ggml_cuda_get_device();
    const int nsm    = ggml_cuda_info().devices[device].nsm;
    if (off || !ggml_cuda_icepick_card(ggml_cuda_info().devices[device].cc) || !ggml_cuda_fits_smem(nbytes_shared) || !mask || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7]) {
        return false;
    }
    constexpr int D = FATTN_WIN_D, ncols1 = FATTN_WIN_NCOLS1, ncols2 = FATTN_WIN_NCOLS2, ncols = ncols1*ncols2;
    const int n_tokens  = Q->ne[1];
    const int n_cells   = K->ne[1];
    const int gqa_ratio = Q->ne[2]/K->ne[2];
    // below 256 tokens a tile has more blocks than steps to leave out
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 || Q->ne[0] != D || K->ne[0] != D ||
            V->ne[0] != D || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[2] % K->ne[2] != 0 || n_tokens < 256 || n_cells % FATTN_KQ_STRIDE != 0 ||
            n_cells/nbatch_fa > FATTN_WIN_STEPS || mask->ne[0] != n_cells || mask->ne[1] < n_tokens || mask->ne[2] != 1 || mask->ne[3] != 1 || !ggml_cuda_is_aligned(mask, 16) ||
            ggml_get_op_params_f32(dst, 1) != 0.0f) {
        return false;
    }

    // the cuts of launch_fattn, they depend on the number of blocks that its kernel can have
    const int iter_k     = n_cells/nbatch_fa;
    const int iter_j     = (n_tokens + ncols1 - 1)/ncols1;
    const int iter_z_gqa = (gqa_ratio + ncols2 - 1)/ncols2;
    const int n_tiles    = iter_j*iter_z_gqa*K->ne[2];
    int per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, old_kernel, nthreads, nbytes_shared));
    const int raw     = std::min<int64_t>(per_sm*nsm, int64_t(iter_k)*n_tiles);
    const int rounded = raw/n_tiles*n_tiles;
    const int blocks  = rounded > 0 && 100*(raw - rounded)/raw <= 5 ? rounded : raw;

    const int per_block = (int64_t(iter_k)*n_tiles/blocks + iter_k)/iter_k + 1; // no block has more pieces
    if (blocks*per_block > FATTN_BAL_MAX_PIECES || blocks <= nsm) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<uint64_t>       visible(ctx.pool(), iter_j);
    ggml_cuda_pool_alloc<fattn_bal_plan> plan(ctx.pool(), 1);
    ggml_cuda_pool_alloc<float2>         dst_meta(ctx.pool());
    if (n_tiles % blocks != 0) {
        dst_meta.alloc(size_t(blocks)*ncols*(2 + D/2));
    }
    ggml_cuda_kernel_launch(flash_attn_window_visible, ggml_cuda_kernel_launch_params(dim3(iter_j), dim3(256), 2*sizeof(int), stream),
        (const half *) mask->data, visible.get(), n_cells, n_tokens, nbatch_fa, (int64_t) (mask->nb[1]/sizeof(half)));

    fattn_win_params p = {};
    p.Q          = (const float2 *) Q->data;
    p.K          = (const half2  *) K->data;
    p.V          = (const half2  *) V->data;
    p.mask       = (const half   *) mask->data;
    p.visible    = visible.get();
    p.dst        = (float        *) dst->data;
    p.dst_meta   = dst_meta.ptr;
    p.plan       = plan.get();
    p.scale      = ggml_get_op_params_f32(dst, 0);
    p.ne01       = init_fastdiv_values(Q->ne[1]);
    p.ne02       = Q->ne[2];
    p.ne11       = n_cells;
    p.gqa_ratio  = gqa_ratio;
    p.iter_z_gqa = iter_z_gqa;
    p.iter_j     = iter_j;
    p.iter_k     = iter_k;
    p.n_tiles    = n_tiles;
    p.n_blocks   = blocks;
    p.n_sms      = nsm;
    p.s01 = Q->nb[1]/sizeof(float2); p.s02 = Q->nb[2]/sizeof(float2);
    p.s11 = K->nb[1]/sizeof(half2);  p.s12 = K->nb[2]/sizeof(half2);
    p.s21 = V->nb[1]/sizeof(half2);  p.s22 = V->nb[2]/sizeof(half2);
    p.s31 = mask->nb[1]/sizeof(half);
    ggml_cuda_kernel_launch(flash_attn_window_plan, ggml_cuda_kernel_launch_params(dim3(1, 1, 1), dim3(1024, 1, 1), (iter_k + 1)*sizeof(int), stream), p, per_block);

    const auto kernel = sums == FATTN_SUMS_OLD ? flash_attn_ext_f16_window<FATTN_SUMS_OLD> : sums == FATTN_SUMS_TOTAL ? flash_attn_ext_f16_window<FATTN_SUMS_TOTAL> : flash_attn_ext_f16_window<FATTN_SUMS_GROUPS>;
    static bool raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!raised[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        raised[device] = true;
    }
    ggml_cuda_kernel_launch(kernel, ggml_cuda_kernel_launch_params(dim3(per_sm*nsm, 1, 1), dim3(WARP_SIZE, nthreads/WARP_SIZE, 1), nbytes_shared, stream), p);

    // the second job of launch_fattn
    const int ntiles_z = iter_z_gqa*K->ne[2];
    if (blocks % n_tiles == 0 && blocks > n_tiles) {
        ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<D, ncols1, ncols2>, ggml_cuda_kernel_launch_params(dim3(n_tiles, ncols1, ncols2), dim3(D, 1, 1), 0, stream),
            (float *) dst->data, dst_meta.ptr, (int) Q->ne[1], (int) Q->ne[2], (int) K->ne[2], blocks, gqa_ratio, blocks/n_tiles,
            init_fastdiv_values(iter_j*ntiles_z), init_fastdiv_values(iter_j*iter_z_gqa), init_fastdiv_values(iter_j));
    } else if (n_tiles % blocks != 0) {
        ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<D, ncols1, ncols2>, ggml_cuda_kernel_launch_params(dim3(blocks, ncols1, ncols2), dim3(D, 1, 1), 0, stream),
            (float *) dst->data, dst_meta.ptr, (int) Q->ne[1], (int) Q->ne[2], gqa_ratio, iter_k*n_tiles,
            init_fastdiv_values(iter_k*iter_j*ntiles_z), init_fastdiv_values(iter_k*iter_j*iter_z_gqa), init_fastdiv_values(iter_k*iter_j), init_fastdiv_values(iter_k));
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: look-window: the look back of a prompt block leaves out the hidden cells\n");
    }
    return true;
}
