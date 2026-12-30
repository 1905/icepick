#pragma once

// The device code of fattn-balanced.cu, a header so that tools/cuda-5090/mm-check can run it on the CPU.

#include "fattn-mma-f16.cuh"

// flash_attn_ext_f16 cuts the work (tiles of 8 tokens x 8 heads, each with the whole length of its list of old words) into equal
// parts, one for each CUDA block. But a list of the look back is filled to a third or a half, and the rest is skipped. So some
// blocks have twice the work of others: with lists of 5,300 of 12,288 words the fullest SM has 346 steps, the mean is 249.
// The cuts have to stay, they decide the order of the float sums. So the pieces between the cuts stay the same, and each is
// computed as before, with its results at the same places. Only who computes a piece changes: the first block on an SM takes one
// of the longest pieces, the second one a short piece that fits to it, then each block takes the longest piece that is left.

static constexpr int FATTN_BAL_MAX_PIECES = 1024;
static constexpr int FATTN_BAL_MAX_SMS    = 512;  // the numbers of the SMs can have gaps
static constexpr int FATTN_BAL_MAX_STEPS  = 1023; // steps of nbatch_fa old words in a list, one thread for each

struct fattn_bal_piece {
    int block; // of flash_attn_ext_f16
    int kbc;   // first step
};

struct fattn_bal_plan {
    int n_pieces;
    int n_pairs;                        // SMs that start with a long and a short piece
    int next;                           // the next piece that belongs to no pair
    int first;                          // SMs that have started
    int sm_count[FATTN_BAL_MAX_SMS];    // blocks that have started on an SM
    int sm_rank [FATTN_BAL_MAX_SMS];    // 1 + the long piece of the SM
    int taken   [FATTN_BAL_MAX_PIECES];
    fattn_bal_piece pieces[FATTN_BAL_MAX_PIECES]; // the longest one first
};

struct fattn_bal_params {
    const float2 * Q;
    const half2  * K;
    const half2  * V;
    const half   * mask;
    const int    * KV_max;
    const int    * KV_rows;
    float        * dst;
    float2       * dst_meta;
    fattn_bal_plan * plan;

    float scale;
    uint3 ne01;
    int   ne02;  // heads
    int   ne12;  // heads of K and V
    int   ne11;  // length of a list
    int   gqa_ratio;
    int   iter_z_gqa;
    int   iter_k;
    int   n_tiles;
    int   n_blocks; // of flash_attn_ext_f16
    int   nbatch_fa;
    int   n_sms;

    int     s01, s02, s03;
    int     s11, s12;
    int     s21, s22;
    int     s31;
    int64_t s33;
};

// The part of a tile that flash_attn_ext_f16 computes in one go, see there. One tile of 8 tokens per sequence
struct fattn_bal_range {
    int tile;
    int kb0_start;
    int kb0_stop;
    int kb0_rot;
    int kb0_max;

    __device__ __forceinline__ void set(const fattn_bal_params & p, const fattn_bal_piece & piece) {
        const int64_t total     = int64_t(p.iter_k)*p.n_tiles;
        const int     kbc0      = int64_t(piece.block + 0)*total / p.n_blocks;
        const int     kbc_stop  = int64_t(piece.block + 1)*total / p.n_blocks;
        tile      = piece.kbc / p.iter_k;
        kb0_start = piece.kbc % p.iter_k;
        kb0_stop  = min(p.iter_k, kb0_start + kbc_stop - piece.kbc);
        int kbc_tile = kbc0;
        if (kb0_start != 0) {
            const int64_t b_first = ((piece.kbc - kb0_start + 1)*int64_t(p.n_blocks) - 1) / total;
            kbc_tile = b_first*total / p.n_blocks;
        }
        kb0_rot = (piece.kbc - kbc_tile) % p.iter_k;
        kb0_max = p.KV_max[tile/(p.iter_z_gqa*p.ne12)] / p.nbatch_fa;
    }

    // the steps that are not skipped, as in flash_attn_ext_f16_process_tile
    __device__ __forceinline__ int live(const int iter_k) const {
        const int stop = kb0_rot + kb0_stop - kb0_start;
        return max(1, max(0, min(stop, kb0_max) - kb0_rot) + max(0, min(stop - iter_k, kb0_max)));
    }
};

extern __shared__ int fattn_bal_shared[];

// flash_attn_mask_to_KV_max looks at 256 columns of the mask of a group after the other, from the end, and waits for each. Here a block
// looks at all of them at the same time: KV_max is the end of the last 256 columns with a value that is not infinite
__launch_bounds__(512, 1)
static __global__ void flash_attn_balance_ends(const half * mask, int * KV_max, const int n_list, const int n_rows, const int64_t s_row, const int64_t s_group) {
    constexpr int n_vals = sizeof(int4)/sizeof(half);
    mask += blockIdx.x*s_group;
    if (threadIdx.x == 0) {
        fattn_bal_shared[0] = 0;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();
    int end = 0;
#pragma unroll 1
    for (int i = threadIdx.x; i < n_list/n_vals; i += blockDim.x) {
        int seen = 0;
#pragma unroll 1
        for (int j = 0; j < n_rows; ++j) {
            const int4 v = ((const int4 *) (mask + j*s_row))[i];
            // F16: infinity is 0x7C00 without the sign
            seen |= ((v.x & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.y & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.z & 0x7FFF7FFF) ^ 0x7C007C00) | ((v.w & 0x7FFF7FFF) ^ 0x7C007C00);
        }
        end = seen != 0 ? (i*n_vals/FATTN_KQ_STRIDE + 1)*FATTN_KQ_STRIDE : end;
    }
    atomicMax(&fattn_bal_shared[0], end);
    __syncthreads();
    if (threadIdx.x == 0) {
        KV_max[blockIdx.x] = fattn_bal_shared[0];
    }
}

// One block: the live steps of all pieces, sorted by counting. per_block: the largest number of pieces of a block
static __global__ void flash_attn_balance_plan(const fattn_bal_params p, const int per_block) {
    const int tid = threadIdx.x;
    int * count   = fattn_bal_shared; // iter_k + 1, count[1 + bin]: the pieces of a bin, then count[bin]: the pieces of the bins before it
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
        fattn_bal_range range;
        range.set(p, piece);
        bin = p.iter_k - range.live(p.iter_k); // the longest pieces first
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

// The number of the SM only guides who takes what, no result depends on it
static __device__ __forceinline__ int fattn_bal_smid() {
    int id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

static __device__ __forceinline__ bool fattn_bal_take(fattn_bal_plan * plan, const int i) {
    return atomicExch(&plan->taken[i], 1) == 0;
}

// for one thread of a block: a piece that nobody has taken, or -1 if the order has ended
static __device__ __forceinline__ int fattn_bal_next(fattn_bal_plan * plan, const bool start) {
    if (start) {
        const int n_pairs = plan->n_pairs;
        const int sm      = fattn_bal_smid() % FATTN_BAL_MAX_SMS;
        const int slot    = atomicAdd(&plan->sm_count[sm], 1);
        int want = -1;
        if (slot == 0) {
            const int rank = atomicAdd(&plan->first, 1);
            if (rank < n_pairs) {
                atomicExch(&plan->sm_rank[sm], rank + 1);
                want = rank;
            }
        } else if (slot == 1) {
            // the other block has started just before. Without an answer this one goes on with the next piece
            for (int i = 0; i < 64 && want < 0; ++i) {
                const int rank1 = atomicAdd(&plan->sm_rank[sm], 0);
                want = rank1 > 0 ? 2*n_pairs - rank1 : -1;
            }
        }
        if (want >= 0 && fattn_bal_take(plan, want)) {
            return want;
        }
    }
    for (;;) {
        const int i = atomicAdd(&plan->next, 1);
        if (i >= plan->n_pieces) {
            return -1;
        }
        if (fattn_bal_take(plan, i)) {
            return i;
        }
    }
}

// The last look: the pairs of SMs whose blocks did not come. Every block looks before it ends, so no piece can be left over
static __device__ __forceinline__ int fattn_bal_left_over(fattn_bal_plan * plan, const int tid, const int nthreads) {
    for (int n_try = 0; ; ++n_try) {
        int low = INT_MAX;
        for (int i = tid; i < 2*plan->n_pairs; i += nthreads) {
            // an atomic read cannot see an old value, so this loop ends
            if ((n_try == 0 ? ((const volatile int *) plan->taken)[i] : atomicAdd(&plan->taken[i], 0)) == 0) {
                low = i;
                break;
            }
        }
        if (tid == 0) {
            fattn_bal_shared[0] = INT_MAX;
        }
        __syncthreads();
        atomicMin(&fattn_bal_shared[0], low);
        __syncthreads();
        low = fattn_bal_shared[0];
        __syncthreads();
        if (low == INT_MAX) {
            return -1;
        }
        if (tid == 0) {
            fattn_bal_shared[0] = fattn_bal_take(plan, low);
        }
        __syncthreads();
        const bool mine = fattn_bal_shared[0] != 0;
        __syncthreads();
        if (mine) {
            return low;
        }
    }
}

template <bool needs_fixup, bool is_fixup>
static __device__ __forceinline__ void fattn_bal_compute(const fattn_bal_params & p, const fattn_bal_range & range, const int block) {
    constexpr int D = 256, ncols1 = 8, ncols2 = 8;
    constexpr int nwarps = ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2)/WARP_SIZE;
    using T_KV = decltype(ggml_cuda_fattn_kv_dtype<GGML_TYPE_F16>());

    // as in flash_attn_ext_f16 with one tile of tokens per sequence
    const int sequence = range.tile / (p.iter_z_gqa*p.ne12);
    const int z_KV     = range.tile % (p.iter_z_gqa*p.ne12) / p.iter_z_gqa;
    const int zt_gqa   = range.tile % p.iter_z_gqa;
    const int zt_Q     = z_KV*p.gqa_ratio + zt_gqa*ncols2;

    flash_attn_ext_f16_process_tile<D, D, ncols1, ncols2, nwarps, false, false, false, false, needs_fixup, is_fixup, T_KV, T_KV>(
        p.Q + p.s03*sequence + p.s02*zt_Q, p.K + p.s12*z_KV, p.V + p.s22*z_KV, p.mask + p.s33*sequence, p.KV_rows + int64_t(sequence)*p.ne11, nullptr,
        ((float2 *) p.dst) + (sequence*p.ne01.z*p.ne02 + zt_Q)*(D/2), p.dst_meta, p.scale, 1.0f, 0.0f,
        p.ne01, p.ne02, p.gqa_ratio, p.ne11, p.s01, p.s02, p.s11, p.s21, p.s31, fattn_bias_indexed{nullptr, nullptr, 0, 0, 0, make_uint3(0, 0, 0)}, /*jt =*/ 0, zt_gqa,
        range.kb0_rot, range.kb0_rot + range.kb0_stop - range.kb0_start, range.kb0_max, block, p.n_blocks);
}

#ifndef FATTN_BAL_STOP // for mm-check, where one block runs after the other
#define FATTN_BAL_STOP(n_done) false
#endif

__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(256, 256, 64), ggml_cuda_fattn_mma_get_occupancy(256, 256, 64))
static __global__ void flash_attn_ext_f16_balanced(const fattn_bal_params p) {
    ggml_cuda_pdl_sync();
    constexpr int nthreads = ggml_cuda_fattn_mma_get_nthreads(256, 256, 64);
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
        fattn_bal_range range;
        range.set(p, piece);
        if (range.kb0_stop != p.iter_k) {
            fattn_bal_compute<false, true >(p, range, piece.block); // others have the end of the tile
        } else if (range.kb0_start == 0) {
            fattn_bal_compute<false, false>(p, range, piece.block); // the whole tile
        } else {
            fattn_bal_compute<true,  false>(p, range, piece.block); // others have the beginning
        }
    }
}
