#include "fattn-balanced-kernel.cuh"

#include "../ggml-icepick.h"
#include "icepick-cards.cuh"

// The launches of launch_fattn (fattn-common.cuh) for the look back of qwen4exp prompt blocks: groups of 8 tokens that share a list of
// old words, 256 values per head, F16 keys and values, 8 query heads for each head of old words. ICEPICK_OFF=look-balance switches it off
bool ggml_cuda_flash_attn_ext_balanced(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const void * old_kernel, const int nthreads, const size_t nbytes_shared, const int nbatch_fa) {
    static const bool off = icepick_off("look-balance");

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * rows = dst->src[5];

    const int device = ggml_cuda_get_device();
    const int nsm    = ggml_cuda_info().devices[device].nsm;
    if (off || !ggml_cuda_icepick_card(ggml_cuda_info().devices[device].cc) || !ggml_cuda_fits_smem(nbytes_shared) || !mask || !rows || dst->src[4] || dst->src[6] || dst->src[7]) {
        return false;
    }
    constexpr int D = 256, ncols1 = 8, ncols2 = 8, ncols = ncols1*ncols2;
    const int n_list    = rows->ne[0];
    const int n_groups  = Q->ne[3];
    const int gqa_ratio = Q->ne[2]/K->ne[2];
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 || rows->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32 ||
            Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || Q->ne[1] != ncols1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[2] % K->ne[2] != 0 ||
            n_list % FATTN_KQ_STRIDE != 0 || FATTN_KQ_STRIDE % nbatch_fa != 0 || n_list/nbatch_fa > FATTN_BAL_MAX_STEPS ||
            mask->ne[0] != n_list || mask->ne[1] != ncols1 || mask->ne[2] != 1 || mask->ne[3] != n_groups || !ggml_is_contiguous(rows) || rows->ne[1] != n_groups) {
        return false;
    }
    float max_bias = ggml_get_op_params_f32(dst, 1);
    if (max_bias != 0.0f) {
        return false;
    }

    // the cuts of launch_fattn, they depend on the number of blocks that its kernel can have
    const int iter_k     = n_list/nbatch_fa;
    const int iter_z_gqa = (gqa_ratio + ncols2 - 1)/ncols2;
    const int n_tiles    = iter_z_gqa*K->ne[2]*n_groups;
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
    ggml_cuda_pool_alloc<int>            KV_max(ctx.pool(), n_groups);
    ggml_cuda_pool_alloc<fattn_bal_plan> plan(ctx.pool(), 1);
    ggml_cuda_pool_alloc<float2>         dst_meta(ctx.pool());
    if (n_tiles % blocks != 0) {
        dst_meta.alloc(size_t(blocks)*ncols*(2 + D/2));
    }

    const dim3 block_dim(WARP_SIZE, nthreads/WARP_SIZE, 1);
    if (ggml_cuda_is_aligned(mask, 16)) {
        ggml_cuda_kernel_launch(flash_attn_balance_ends, ggml_cuda_kernel_launch_params(dim3(n_groups), dim3(512), sizeof(int), stream),
            (const half *) mask->data, KV_max.get(), n_list, (int) ncols1, (int64_t) (mask->nb[1]/sizeof(half)), (int64_t) (mask->nb[3]/sizeof(half)));
    } else {
        launch_fattn_mask_to_KV_max<ncols1>(ggml_cuda_kernel_launch_params(dim3(1, n_groups, 1), dim3(FATTN_KQ_STRIDE/2, 1, 1), 0, stream),
            (const half2 *) mask->data, KV_max.get(), n_list/FATTN_KQ_STRIDE, mask->nb[1]/sizeof(half2), init_fastdiv_values(mask->ne[3]), mask->nb[3]/sizeof(half2));
        CUDA_CHECK(cudaGetLastError());
    }

    fattn_bal_params p = {};
    p.Q          = (const float2 *) Q->data;
    p.K          = (const half2  *) K->data;
    p.V          = (const half2  *) V->data;
    p.mask       = (const half   *) mask->data;
    p.KV_max     = KV_max.get();
    p.KV_rows    = (const int    *) rows->data;
    p.dst        = (float        *) dst->data;
    p.dst_meta   = dst_meta.ptr;
    p.plan       = plan.get();
    p.scale      = ggml_get_op_params_f32(dst, 0);
    p.ne01       = init_fastdiv_values(Q->ne[1]);
    p.ne02       = Q->ne[2];
    p.ne12       = K->ne[2];
    p.ne11       = n_list;
    p.gqa_ratio  = gqa_ratio;
    p.iter_z_gqa = iter_z_gqa;
    p.iter_k     = iter_k;
    p.n_tiles    = n_tiles;
    p.n_blocks   = blocks;
    p.nbatch_fa  = nbatch_fa;
    p.n_sms      = nsm;
    p.s01 = Q->nb[1]/sizeof(float2); p.s02 = Q->nb[2]/sizeof(float2); p.s03 = Q->nb[3]/sizeof(float2);
    p.s11 = K->nb[1]/sizeof(half2);  p.s12 = K->nb[2]/sizeof(half2);
    p.s21 = V->nb[1]/sizeof(half2);  p.s22 = V->nb[2]/sizeof(half2);
    p.s31 = mask->nb[1]/sizeof(half); p.s33 = mask->nb[3]/sizeof(half);

    ggml_cuda_kernel_launch(flash_attn_balance_plan, ggml_cuda_kernel_launch_params(dim3(1, 1, 1), dim3(1024, 1, 1), (iter_k + 1)*sizeof(int), stream), p, per_block);

    static bool raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!raised[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(flash_attn_ext_f16_balanced), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared));
        raised[device] = true;
    }
    ggml_cuda_kernel_launch(flash_attn_ext_f16_balanced, ggml_cuda_kernel_launch_params(dim3(per_sm*nsm, 1, 1), block_dim, nbytes_shared, stream), p);

    // the second job of launch_fattn
    const int ntiles_z = iter_z_gqa*K->ne[2];
    if (blocks % n_tiles == 0 && blocks > n_tiles) {
        ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_uniform<D, ncols1, ncols2>, ggml_cuda_kernel_launch_params(dim3(n_tiles, ncols1, ncols2), dim3(D, 1, 1), 0, stream),
            (float *) dst->data, dst_meta.ptr, (int) Q->ne[1], (int) Q->ne[2], (int) K->ne[2], blocks, gqa_ratio, blocks/n_tiles,
            init_fastdiv_values(ntiles_z), init_fastdiv_values(iter_z_gqa), init_fastdiv_values(1));
    } else if (n_tiles % blocks != 0) {
        ggml_cuda_kernel_launch(flash_attn_stream_k_fixup_general<D, ncols1, ncols2>, ggml_cuda_kernel_launch_params(dim3(blocks, ncols1, ncols2), dim3(D, 1, 1), 0, stream),
            (float *) dst->data, dst_meta.ptr, (int) Q->ne[1], (int) Q->ne[2], gqa_ratio, iter_k*n_tiles,
            init_fastdiv_values(iter_k*ntiles_z), init_fastdiv_values(iter_k*iter_z_gqa), init_fastdiv_values(iter_k), init_fastdiv_values(iter_k));
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: prompt blocks use the look-balance kernel\n");
    }
    return true;
}
