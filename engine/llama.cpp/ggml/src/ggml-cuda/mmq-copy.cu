#include "mmq-copy.cuh"
#include "mmq-copy-kernel.cuh"
#include "mmq-few.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "../ggml-icepick.h"

#include <algorithm>
#include <climits>

static bool mmq_copy_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

// The blocks of mul_mat_q if it cuts k for this matrix, else 0. As in launch_mul_mat_q_impl, with one column of tiles
static int mmq_copy_nb(const int64_t nrows, const int64_t nunits) {
    const int     nsm    = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t ntiles = (nrows + MMQ_COPY_TILE - 1)/MMQ_COPY_TILE;
    const int64_t nwaves = (ntiles + nsm - 1)/nsm;
    const int64_t nb     = 100*ntiles/(nsm*nwaves) >= 90 ? ntiles : std::min<int64_t>(nsm, ntiles*nunits);
    return nb == ntiles ? 0 : (int) nb;
}

bool ggml_cuda_copy_rows_supported(const ggml_tensor * mm) {
    static const bool off = icepick_off("copy-rows");
    if (off || mm->op != GGML_OP_MUL_MAT || !ggml_cuda_icepick_card(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) ||
            !ggml_cuda_fits_smem(MMQ_COPY_NSTAGES*mmq_copy_nbytes_stage(8, MMQ_COPY_MAX_ROWS/MMQ_FEW_NCOLS))) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || x->ne[1] < 25 || x->ne[1] > MMQ_COPY_MAX_ROWS ||
            !ggml_is_matrix(w) || !ggml_is_matrix(x) || w->ne[0] % QK_K != 0 || w->nb[0] != ggml_type_size(w->type) || x->nb[0] != sizeof(float) || !mmq_copy_is_weight(w) ||
            !ggml_cuda_is_aligned(w, 16) || !ggml_cuda_is_aligned(x, 16) || w->nb[1] % 16 != 0 || ggml_get_src_scale(mm, 0) != nullptr ||
            (ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE && ggml_get_op_params_i32(mm, 1) != GGML_HINT_SAME_SUMS)) {
        return false;
    }
    // the counts of the kernel are 32 bits
    const int64_t nunits = w->ne[0]/QK_K;
    const int64_t n      = (w->ne[1] + MMQ_COPY_TILE - 1)/MMQ_COPY_TILE*nunits;
    return w->ne[1] < INT_MAX/2 && n*std::max<int64_t>(1, mmq_copy_nb(w->ne[1], nunits) + 1) < INT_MAX;
}

template <int NCG, bool one, int NW, mmq_copy_mode mode, bool has_gate>
static void launch_mul_mat_q4_K_copy(ggml_backend_cuda_context & ctx, const mmq_copy_params & a, const int nblocks) {
    const int nbytes_shared = MMQ_COPY_NSTAGES*mmq_copy_nbytes_stage(NW, NCG);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q4_K_copy<NCG, one, NW, mode, has_gate>), nbytes_shared);
    ggml_cuda_kernel_launch(mul_mat_q4_K_copy<NCG, one, NW, mode, has_gate>,
        ggml_cuda_kernel_launch_params(dim3(nblocks), dim3(WARP_SIZE, NW), nbytes_shared, ctx.stream()), a);
}

template <int NW, mmq_copy_mode mode, bool has_gate>
static void launch_mul_mat_q4_K_copy_ncg(ggml_backend_cuda_context & ctx, const mmq_copy_params & a, const int nblocks) {
    if (a.ncols <= 40) {
        launch_mul_mat_q4_K_copy<5, false, NW, mode, has_gate>(ctx, a, nblocks);
    } else if (a.ncols <= 56) {
        launch_mul_mat_q4_K_copy<7, false, NW, mode, has_gate>(ctx, a, nblocks);
    } else if (a.ncols <= 64) {
        launch_mul_mat_q4_K_copy<8, false, NW, mode, has_gate>(ctx, a, nblocks);
    } else if (a.ncols == 65) {
        launch_mul_mat_q4_K_copy<9, true, NW, mode, has_gate>(ctx, a, nblocks); // 64 copied tokens and the one in front of them
    } else {
        launch_mul_mat_q4_K_copy<9, false, NW, mode, has_gate>(ctx, a, nblocks);
    }
}

static void mmq_copy_logged() {
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: copy-rows: Q4_K matrices with 25 to %d rows use their own kernel\n", MMQ_COPY_MAX_ROWS);
    }
}

void ggml_cuda_mul_mat_q_copy(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    GGML_ASSERT(n >= 1 && n <= MUSE_MAX_PRODUCTS);
    const ggml_tensor * w0 = nodes[0]->src[0];
    ggml_cuda_pool_alloc<int4> own(ctx.pool());

    mmq_copy_params a = {};
    a.y         = ggml_cuda_mmq_few_rows_ds4(ctx, nodes[0], own);
    a.row_bytes = w0->nb[1];
    a.nunits    = (int) (w0->ne[0]/QK_K);
    a.ncols     = (int) nodes[0]->src[1]->ne[1];
    a.ncg       = (a.ncols + MMQ_FEW_NCOLS - 1)/MMQ_FEW_NCOLS;
    bool cuts = false;
    for (int k = 0; k < n; ++k) {
        GGML_ASSERT(ggml_cuda_copy_rows_supported(nodes[k]));
        a.nb[k] = mmq_copy_nb(nodes[k]->src[0]->ne[1], a.nunits);
        cuts    = cuts || a.nb[k] > 0;
    }
    mmq_copy_logged();

    if (!cuts) {
        const int nblocks = ggml_cuda_products_init(a.p, nodes, n, MMQ_COPY_TILE);
        launch_mul_mat_q4_K_copy_ncg<8, MMQ_COPY_PLAIN, false>(ctx, a, nblocks);
        return;
    }
    // One matrix: the blocks of mul_mat_q have the same work each, but need a second job. Blocks with whole rows would leave SMs without work
    const int64_t ntiles = (w0->ne[1] + MMQ_COPY_TILE - 1)/MMQ_COPY_TILE;
    if (n == 1 && a.nb[0]/ntiles + 1 <= MMQ_COPY_MAX_PARTS) {
        ggml_cuda_products_init(a.p, nodes, 1, MMQ_COPY_TILE);
        ggml_cuda_pool_alloc<float> tmp(ctx.pool(), size_t(a.nb[0])*a.ncols*MMQ_COPY_TILE);
        a.tmp = tmp.get();
        launch_mul_mat_q4_K_copy_ncg<8, MMQ_COPY_CUT, false>(ctx, a, a.nb[0]);
        const dim3 grid(ntiles, (a.ncols + MMQ_COPY_ADD_COLS - 1)/MMQ_COPY_ADD_COLS);
        ggml_cuda_kernel_launch(mmq_copy_add_parts, ggml_cuda_kernel_launch_params(grid, dim3(MMQ_COPY_TILE), 0, ctx.stream()),
            a.p.dst[0], (const float *) a.tmp, a.p.nrows[0], a.ncols, a.p.stride_col_dst[0], a.nunits, a.nb[0]);
        return;
    }
    // several matrices, or short ones that mul_mat_q cuts into many parts
    const int nblocks = ggml_cuda_products_init(a.p, nodes, n, MMQ_COPY_TILE/2);
    launch_mul_mat_q4_K_copy_ncg<4, MMQ_COPY_WHOLE, false>(ctx, a, nblocks);
}

bool ggml_cuda_mul_mat_q_copy_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu, const ggml_cuda_mm_fusion_args_host & fusion) {
    // glu: src[0] is the matmul with gate, src[1] the one with up
    if (glu->op != GGML_OP_GLU || glu->src[1] == nullptr || glu->src[0]->src[0] != gate || glu->src[1]->src[0] != up || glu->src[1]->src[1] != src1 || glu->type != GGML_TYPE_F32 ||
            fusion.glu_op != GGML_GLU_OP_SWIGLU || !ggml_cuda_copy_rows_supported(glu->src[0]) || !ggml_cuda_copy_rows_supported(glu->src[1]) || !ggml_is_contiguous(glu)) {
        return false;
    }
    ggml_cuda_pool_alloc<int4> own(ctx.pool());
    mmq_copy_params a = {};
    a.y         = ggml_cuda_mmq_few_rows_ds4(ctx, glu->src[1], own);
    a.row_bytes = up->nb[1];
    a.nunits    = (int) (up->ne[0]/QK_K);
    a.ncols     = (int) src1->ne[1];
    a.ncg       = (a.ncols + MMQ_FEW_NCOLS - 1)/MMQ_FEW_NCOLS;
    a.p.x[0]    = (const char *) up->data;
    a.p.x[1]    = (const char *) gate->data;
    a.p.dst[0]  = (float *) glu->data;
    a.p.nrows[0]          = (int) up->ne[1];
    a.p.stride_col_dst[0] = (int) (glu->nb[1]/sizeof(float));
    mmq_copy_logged();
    launch_mul_mat_q4_K_copy_ncg<8, MMQ_COPY_PLAIN, true>(ctx, a, (int) ((up->ne[1] + MMQ_COPY_TILE/2 - 1)/(MMQ_COPY_TILE/2)));
    return true;
}
