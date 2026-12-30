#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-ring.cuh"
#include "mmq-ring-kernel.cuh"
#include "mmq-flow-kernel.cuh"
#include "mmq.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "qwen4-prompt.cuh"
#include "../ggml-icepick.h"

template <int I, int J, int NTX, int NCG, bool has_split>
static void launch_mul_mat_q8_0_ring(mmq_ring_params & p, const int nsm, cudaStream_t stream) {
    p.nti = (p.nrows_x + I - 1)/I;
    p.ntj = (p.ncols   + J - 1)/J;

    const int nbytes_shared = MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(I, J);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_ring<I, J, NTX, NCG, has_split>), nbytes_shared);
    mul_mat_q8_0_ring<I, J, NTX, NCG, has_split><<<std::min(p.nti*p.ntj, nsm), dim3(WARP_SIZE, MMQ_RING_NTHREADS/WARP_SIZE), nbytes_shared, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// Clocks of the block with the most tiles: per stage the longer one of the products (75 % of 1024 per clock) and of the copies
// (16 bytes per clock and SM from L2), and a start for each tile.
static int64_t mmq_ring_cost(const int64_t nrows_x, const int64_t ncols, const int64_t nstages, const int nsm, const int I, const int J) {
    const int64_t ntiles  = ((nrows_x + I - 1)/I)*((ncols + J - 1)/J);
    const int64_t nblocks = std::min<int64_t>(ntiles, nsm);
    const int64_t stage   = std::max<int64_t>(I*J*MMQ_RING_K*4/3/1024, mmq_ring_nbytes_stage(I, J)/16);
    return (ntiles + nblocks - 1)/nblocks*(nstages*stage + 500);
}

// q8-line: mul_mat_q8_0_line for long rows (off by default: lost 10 to 14 % on the RTX 5090). Enable with ICEPICK_ON=q8-line.
static bool mmq_line_off(const int64_t nrows_x) {
    struct switches { bool on, all, s, m, l, xl; };
    static const switches sw = { icepick_on("q8-line"), icepick_off("q8-line"), icepick_off("q8-line-512"), icepick_off("q8-line-2048"), icepick_off("q8-line-8192"), icepick_off("q8-line-12288") };
    return !sw.on || sw.all || (nrows_x <= 512 ? sw.s : nrows_x <= 2048 ? sw.m : nrows_x <= 8192 ? sw.l : sw.xl);
}

static bool ggml_cuda_mul_mat_q_line(ggml_backend_cuda_context & ctx, const mmq_args & args, const int nsm, cudaStream_t stream) {
    const int64_t row_bytes = args.stride_row_x*sizeof(block_q8_0);
    if (mmq_line_off(args.nrows_x) || (args.ncols_x != 2048 && args.ncols_x != 4096) || args.nrows_x < 512 || args.nrows_x % MMQ_RING_TILE != 0) {
        return false;
    }
    mmq_line_params p = {};
    p.x              = args.x;
    p.y              = (const char *) args.y;
    p.dst            = (float *) args.dst;
    p.nrows_x        = args.nrows_x;
    p.ncols          = args.ncols_dst;
    p.nstages        = args.ncols_x/MMQ_RING_K;
    p.stride_col_dst = args.nrows_dst;
    p.row_bytes      = row_bytes;
    p.nti            = (args.nrows_x   + MMQ_RING_TILE - 1)/MMQ_RING_TILE;
    p.ntj            = (args.ncols_dst + MMQ_RING_TILE - 1)/MMQ_RING_TILE;

    // as in launch_mul_mat_q_impl
    const int64_t ntiles     = int64_t(p.nti)*p.ntj;
    const int64_t nwaves     = (ntiles + nsm - 1)/nsm;
    const int64_t efficiency = 100*ntiles/(nsm*nwaves);
    const int64_t nwork      = ntiles*(args.ncols_x/256);
    p.nblocks = efficiency >= 90 ? ntiles : std::min<int64_t>(nsm, nwork);
    if (ntiles*args.ncols_x/QK8_0 >= (1 << 30)) {
        return false;
    }
    const bool has_cuts = p.nblocks != ntiles && ntiles % p.nblocks != 0;

    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (has_cuts) {
        p.tmp = tmp.alloc(size_t(p.nblocks)*MMQ_RING_TILE*MMQ_RING_TILE);
    }

    const int nbytes_shared = MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(MMQ_RING_TILE, MMQ_RING_TILE);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_line, nbytes_shared);
    mul_mat_q8_0_line<<<p.nblocks == ntiles ? std::min<int64_t>(ntiles, nsm) : p.nblocks, dim3(WARP_SIZE, MMQ_LINE_NTHREADS/WARP_SIZE), nbytes_shared, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());

    if (has_cuts) {
        // the second job of launch_mul_mat_q_impl
        const uint3 one = init_fastdiv_values(1);
        const int cc       = ggml_cuda_info().devices[ctx.device].cc;
        const int nthreads = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, MMQ_RING_TILE, false, cc, GGML_PREC_Q8).nthreads/2;
        mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, MMQ_RING_TILE, false, GGML_PREC_Q8, GGML_TYPE_F32><<<dim3(p.nblocks, MMQ_RING_TILE/WARP_SIZE, 1), dim3(WARP_SIZE, nthreads/WARP_SIZE, 1), 0, stream>>>(
            nullptr, nullptr, p.dst, p.tmp, init_fastdiv_values(args.ncols_x/QK8_0), p.nrows_x, p.ncols, p.stride_col_dst, one, 0, one, 0, init_fastdiv_values(p.ntj), make_uint3(0, 0, 0));
        CUDA_CHECK(cudaGetLastError());
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: prompt blocks use the q8-line kernel\n");
    }
    return true;
}

template <int I, int J, int nwarps, bool has_split>
static void launch_mul_mat_q8_0_flow(mmq_ring_params & p, const int nsm, cudaStream_t stream) {
    p.nti = p.nrows_x/I;
    p.ntj = (p.ncols + J - 1)/J;

    const int nbytes_shared = MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(I, J);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_flow<I, J, nwarps, 2, has_split>), nbytes_shared);
    mul_mat_q8_0_flow<I, J, nwarps, 2, has_split><<<std::min(p.nti*p.ntj, nsm), dim3(WARP_SIZE, nwarps), nbytes_shared, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// q8-flow: see mmq-flow-kernel.cuh. 2048 x 12288 with 1,024 columns 176 -> 158 us on the RTX 5090. Switch it off with ICEPICK_OFF=q8-flow
static bool ggml_cuda_mul_mat_q_flow(const mmq_args & args, const int nsm, cudaStream_t stream, const bool mid) {
    static const bool on = !icepick_off("q8-flow");
    const int64_t row_bytes = args.stride_row_x*sizeof(block_q8_0);
    if (!(on || mid) || args.nrows_x % MMQ_RING_TILE != 0 || args.ncols_x % 256 != 0 || row_bytes % 16 != 0 || (uintptr_t) args.x % 16 != 0 || (uintptr_t) args.y % 16 != 0 ||
            args.nrows_x > INT_MAX/2 || args.ncols_dst > INT_MAX/2) {
        return false;
    }
    mmq_ring_params p = {};
    p.x              = args.x;
    p.y              = (const char *) args.y;
    p.dst            = (float *) args.dst;
    p.nrows_x        = args.nrows_x;
    p.ncols          = args.ncols_dst;
    p.nstages        = args.ncols_x/MMQ_RING_K;
    p.stride_col_dst = args.nrows_dst;
    p.row_bytes      = row_bytes;
    if (!mmq_ring_get_split(p.split, args.nrows_x, args.ncols_dst, args.ncols_x, nsm)) {
        return false;
    }
    if (mid && args.ncols_dst <= 80) {
        p.split.any ? launch_mul_mat_q8_0_flow<128, 80, 8, true>(p, nsm, stream) : launch_mul_mat_q8_0_flow<128, 80, 8, false>(p, nsm, stream);
        return true;
    }
    if (mmq_ring_cost(p.nrows_x, p.ncols, p.nstages, nsm, 128, 128) <= mmq_ring_cost(p.nrows_x, p.ncols, p.nstages, nsm, 64, 64)) {
        p.split.any ? launch_mul_mat_q8_0_flow<128, 128, 8, true>(p, nsm, stream) : launch_mul_mat_q8_0_flow<128, 128, 8, false>(p, nsm, stream);
    } else {
        p.split.any ? launch_mul_mat_q8_0_flow< 64,  64, 8, true>(p, nsm, stream) : launch_mul_mat_q8_0_flow< 64,  64, 8, false>(p, nsm, stream);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: prompt blocks use the q8-flow kernel\n");
    }
    return true;
}

bool ggml_cuda_mul_mat_q_ring(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    static const bool off = icepick_off("q8-ring");

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    const int nsm    = ggml_cuda_info().devices[device].nsm;

    // mid-rows: with one column of tiles, mul_mat_q cuts k at the same places for any width of a tile
    const bool mid = ggml_cuda_is_mid_block(args.ncols_dst) && args.J_best >= args.ncols_dst;

    // tuned for prompt blocks on Blackwell
    if (off || !ggml_cuda_icepick_card(cc) || !ggml_cuda_fits_smem(MMQ_RING_NSTAGES*mmq_ring_nbytes_stage(MMQ_RING_TILE, MMQ_RING_TILE)) || args.type_x != GGML_TYPE_Q8_0 || args.type_dst != GGML_TYPE_F32 ||
            args.ids_dst != nullptr || args.fusion.gate != nullptr || (!mid && (args.J_best != MMQ_RING_TILE || args.ncols_dst < 256)) ||
            args.nchannels_x != 1 || args.nchannels_y != 1 || args.nsamples_x != 1 || args.nsamples_y != 1 || args.ncols_y != args.ncols_dst) {
        return false;
    }
    const int64_t row_bytes = args.stride_row_x*sizeof(block_q8_0);
    // for tools/cuda-5090/mm-bench: always the same tile. The bits do not depend on it
    static const int force = getenv("ICEPICK_Q8_TILE") ? atoi(getenv("ICEPICK_Q8_TILE")) : 0;
    if (!force && ggml_cuda_qwen4_prompt_mul_mat_parts(ctx, args.x, args.ncols_x, args.nrows_x, row_bytes, args.y, args.ncols_dst, (float *) args.dst, args.nrows_dst)) {
        return true;
    }
    if (!force && args.ncols_x % 256 == 0 && row_bytes % 16 == 0 && (uintptr_t) args.x % 16 == 0 && (uintptr_t) args.y % 16 == 0 && ggml_cuda_mul_mat_q_line(ctx, args, nsm, stream)) {
        return true;
    }
    // Few columns of a matrix with many rows: the kernel below always computes 80 columns, and the narrow tiles of mul_mat_q are faster on the RTX 5090.
    // 2048 x 8192 with 37 columns 21.9 us and not 23.6, 256 x 8192 with 32 columns 5.51 and not 5.66, 2048 x 12288 with 25 columns 25.4 and not 25.9
    if (mid && ((args.nrows_x == 8192 && args.J_best <= 48) || (args.nrows_x == 12288 && args.J_best <= 32))) {
        return false;
    }
    if (!force && ggml_cuda_mul_mat_q_flow(args, nsm, stream, mid)) {
        return true;
    }
    if (mid) {
        return false;
    }
    // mul_mat_q is faster for two matrices of Qwen4-35B-A3B, measured with 1,024 columns on an RTX 5090: 46.0 us and not 53.2 for
    // 8192 x 260, 126.6 us and not 139.9 for 2048 x 8192
    if (!force && (args.ncols_x == 8192 || (args.ncols_x == 2048 && args.nrows_x == 8192))) {
        return false;
    }
    if (args.ncols_x % 256 != 0 || row_bytes % 16 != 0 || (uintptr_t) args.x % 16 != 0 || (uintptr_t) args.y % 16 != 0 ||
            args.nrows_x > INT_MAX/2 || args.ncols_dst > INT_MAX/2) {
        return false;
    }

    mmq_ring_params p = {};
    p.x              = args.x;
    p.y              = (const char *) args.y;
    p.dst            = (float *) args.dst;
    p.nrows_x        = args.nrows_x;
    p.ncols          = args.ncols_dst;
    p.nstages        = args.ncols_x/MMQ_RING_K;
    p.stride_col_dst = args.nrows_dst;
    p.row_bytes      = row_bytes;
    if (!mmq_ring_get_split(p.split, args.nrows_x, args.ncols_dst, args.ncols_x, nsm)) {
        return false;
    }

    const int64_t cost_128_128 = mmq_ring_cost(p.nrows_x, p.ncols, p.nstages, nsm, 128, 128);
    const int64_t cost_64_64   = mmq_ring_cost(p.nrows_x, p.ncols, p.nstages, nsm,  64,  64);
    const int64_t cost_32_64   = mmq_ring_cost(p.nrows_x, p.ncols, p.nstages, nsm,  32,  64);
    if (force ? force == 128 : cost_128_128 <= cost_64_64 && cost_128_128 <= cost_32_64) {
        if (p.split.any) {
            launch_mul_mat_q8_0_ring<128, 128, 2, 2, true>(p, nsm, stream);
        } else {
            launch_mul_mat_q8_0_ring<128, 128, 2, 2, false>(p, nsm, stream);
        }
    } else if (force ? force == 64 : cost_64_64 <= cost_32_64) {
        launch_mul_mat_q8_0_ring< 64,  64, 1, 2, true>(p, nsm, stream);
    } else {
        launch_mul_mat_q8_0_ring< 32,  64, 1, 4, true>(p, nsm, stream);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: prompt blocks use the q8-ring kernel\n", __func__);
    }
    return true;
}
