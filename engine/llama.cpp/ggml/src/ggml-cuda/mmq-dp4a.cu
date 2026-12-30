#include "mmq-dp4a.cuh"
#include "mmq-dp4a-kernel.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "quantize.cuh"

static bool dp4a_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

bool ggml_cuda_dp4a_supported(const ggml_tensor * mm) {
    static const bool on = icepick_on("dp4a-t16");
    if (!on || mm->op != GGML_OP_MUL_MAT || !ggml_cuda_icepick_card(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return w->type == GGML_TYPE_Q4_K && x->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && x->ne[1] >= 2 && x->ne[1] <= DP4A_MAX_ROWS &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_matrix(mm) && ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(mm) &&
        w->ne[0] % QK_K == 0 && w->ne[0] < (1 << 20) && w->ne[1] < (1 << 24) && dp4a_is_weight(w) && ggml_cuda_is_aligned(w, 16) && ggml_get_src_scale(mm, 0) == nullptr &&
        // the order of the sums does not depend on the number of rows, so the hint is met
        (ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SAME_SUMS);
}

template <int NT>
static void launch_mul_mat_q4_K_dp4a(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n, const block_q8_1 * y, const int stride_col_y) {
    int64_t n_rows = 0;
    for (int k = 0; k < n; ++k) {
        n_rows += nodes[k]->src[0]->ne[1];
    }
    const bool narrow = n_rows <= DP4A_NARROW;
    ggml_cuda_products p;
    const int nblocks = ggml_cuda_products_init(p, nodes, n, dp4a_rows_per_block(narrow));
    const ggml_cuda_kernel_launch_params params(dim3(nblocks), dim3(WARP_SIZE, DP4A_NTHREADS/WARP_SIZE), 0, ctx.stream());
    ggml_cuda_kernel_launch(narrow ? mul_mat_q4_K_dp4a<NT, true> : mul_mat_q4_K_dp4a<NT, false>, params, p, y, (int) (nodes[0]->src[0]->ne[0]/QK_K), (int) nodes[0]->src[1]->ne[1], stride_col_y);
}

void ggml_cuda_mul_mat_q_dp4a(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    GGML_ASSERT(n >= 1 && n <= MUSE_MAX_PRODUCTS);
    for (int k = 0; k < n; ++k) {
        GGML_ASSERT(ggml_cuda_dp4a_supported(nodes[k]) && nodes[k]->src[1] == nodes[0]->src[1] && nodes[k]->src[0]->ne[0] == nodes[0]->src[0]->ne[0]);
    }
    // the rows of mul_mat_vec_q: written by the job that computed src1, or by an earlier matmul, or now
    const ggml_tensor * src1    = nodes[0]->src[1];
    const int64_t       ne0     = src1->ne[0];
    const int64_t       ne0_pad = GGML_PAD(ne0, MATRIX_ROW_PADDING);
    const int64_t       n_rows  = src1->ne[1];
    const void * rows = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> own(ctx.pool());
    if (rows == nullptr) {
        const size_t nbytes = n_rows*ne0_pad*sizeof(block_q8_1)/QK8_1;
        void * to = ggml_cuda_convert_claim(ctx, src1, GGML_TYPE_Q8_1, nbytes);
        if (to == nullptr) {
            to = own.alloc(nbytes);
        }
        quantize_row_q8_1_cuda(src1->data, src1->type, to, ne0, src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), ne0_pad, n_rows, 1, 1, ctx.stream());
        rows = to;
    }
    const block_q8_1 * y = (const block_q8_1 *) rows;
    const int stride_col_y = (int) (ne0_pad/QK8_1);
    if (n_rows <= 4) {
        launch_mul_mat_q4_K_dp4a<4>(ctx, nodes, n, y, stride_col_y);
    } else if (n_rows <= 8) {
        launch_mul_mat_q4_K_dp4a<8>(ctx, nodes, n, y, stride_col_y);
    } else {
        launch_mul_mat_q4_K_dp4a<16>(ctx, nodes, n, y, stride_col_y);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: dp4a-t16: Q4_K matrices with 2 to %d rows use the dp4a kernel\n", DP4A_MAX_ROWS);
    }
}
