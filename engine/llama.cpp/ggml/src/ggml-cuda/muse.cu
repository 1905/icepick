#include "muse.cuh"

#include "common-launch.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "icepick-cards.cuh"
#include "mmq-copy.cuh"
#include "mmq-dp4a.cuh"
#include "mmq-few.cuh"
#include "mmq-nv8.cuh"
#include "mmq-q4-flow.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "../ggml-icepick.h"

#include <algorithm>

static bool muse_join_off() {
    static const bool off = icepick_off("join-products");
    return off;
}

static const ggml_tensor * muse_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool muse_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return t->op == GGML_OP_NONE && root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

// a matmul with a Q4_K or NVFP4 weight that can be a part of a joined job. Nothing here depends on the number of rows
static bool muse_is_product(const ggml_tensor * t) {
    const ggml_tensor * w = t->src[0];
    const ggml_tensor * x = t->src[1];
    const ggml_tensor * scale = t->op == GGML_OP_MUL_MAT ? ggml_get_src_scale(t, 0) : nullptr;
    // an NVFP4 file can also have a scale for src1. No kernel here uses it: they all find the scale of the rows themselves
    return t->op == GGML_OP_MUL_MAT && (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_NVFP4) && muse_is_weight(w) && ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % QK_K == 0 && x->type == GGML_TYPE_F32 &&
        ggml_is_matrix(x) && ggml_is_contiguous(x) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (ggml_get_op_params_i32(t, 1) == GGML_HINT_NONE || ggml_get_op_params_i32(t, 1) == GGML_HINT_SAME_SUMS) &&
        (scale == nullptr || (w->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1));
}

// the same kernel would run for both
static bool muse_same_kind(const ggml_tensor * a, const ggml_tensor * b) {
    return a->src[0]->type == b->src[0]->type && a->src[0]->ne[0] == b->src[0]->ne[0] && ggml_prec_get_src(a, 1) == ggml_prec_get_src(b, 1) &&
        ggml_get_op_params_i32(a, 1) == ggml_get_op_params_i32(b, 1);
}

int ggml_cuda_products_init(ggml_cuda_products & p, ggml_tensor * const * nodes, const int n, const int rows_per_block) {
    p = {};
    int nblocks = 0;
    for (int k = 0; k < MUSE_MAX_PRODUCTS; ++k) {
        if (k < n) {
            const ggml_tensor * w     = nodes[k]->src[0];
            const ggml_tensor * scale = ggml_get_src_scale(nodes[k], 0);
            GGML_ASSERT(w->ne[0] == nodes[0]->src[0]->ne[0] && w->nb[1] == nodes[0]->src[0]->nb[1]);
            p.x[k]              = (const char *) w->data;
            p.scale[k]          = scale ? (const float *) scale->data : nullptr;
            p.dst[k]            = (float *) nodes[k]->data;
            p.nrows[k]          = (int) w->ne[1];
            p.stride_col_dst[k] = (int) (nodes[k]->nb[1]/sizeof(float));
            nblocks += (w->ne[1] + rows_per_block - 1)/rows_per_block;
        }
        p.end[k] = nblocks;
    }
    return nblocks;
}

void ggml_cuda_muse_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph) {
    const ggml_cuda_device_info::cuda_device_info & dev = ggml_cuda_info().devices[ctx->device];
    if (muse_join_off() || !ggml_cuda_icepick_card(dev.cc)) {
        return;
    }
    constexpr int horizon = 64; // the gate of a layer comes behind the look back
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * first = cgraph->nodes[i];
        if (!muse_is_product(first)) {
            continue;
        }
        int n = 1;
        for (int j = i + 1; j < cgraph->n_nodes && j < i + horizon && n < MUSE_MAX_PRODUCTS; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            // a node that writes into the rows of src1 in place: what comes behind it reads other values
            if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t) && muse_root(t) == muse_root(first->src[1])) {
                break;
            }
            // it reads only the weight and src1, which the first one reads too, so it can run right behind it
            if (muse_is_product(t) && t->src[1] == first->src[1] && muse_same_kind(t, first)) {
                std::rotate(cgraph->nodes + i + n, cgraph->nodes + j, cgraph->nodes + j + 1);
                ++n;
            }
        }
        i += n - 1;
    }
}

// ---------- 1 to 3 rows: the loop of mul_mat_vec_q ----------

static constexpr int MUSE_WARPS = 4;

// two rows of a matrix per block for 2 and 3 rows of src1, as in calc_rows_per_block. The same order of the sums and the same bits as mul_mat_vec_q
template <ggml_type type, int ncols_dst>
__launch_bounds__(MUSE_WARPS*WARP_SIZE, 1)
static __global__ void muse_products(const ggml_cuda_products p, const block_q8_1 * y, const int ncols_x, const int stride_col_y, const uint32_t early_blocks) {
    constexpr int rows_per_block  = ncols_dst == 1 ? 1 : 2;
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int qi              = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr             = type == GGML_TYPE_NVFP4 ? VDR_NVFP4_Q8_1_MMVQ : VDR_Q4_K_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr*MUSE_WARPS*WARP_SIZE/qi;

    int begin;
    const int    m       = ggml_cuda_products_find(p, blockIdx.x, begin);
    const char * x       = p.x[m];
    const int    nrows_x = p.nrows[m];
    const int    row0    = rows_per_block*(blockIdx.x - begin);
    const int    tid     = WARP_SIZE*threadIdx.y + threadIdx.x;
    const int    nblocks = ncols_x/qk;

    // [TAG_EARLY_LOAD]
    if (blockIdx.x < early_blocks) {
        const size_t row_bytes = size_t(nblocks)*ggml_cuda_type_traits<type>::bs;
        ggml_cuda_prefetch_l2_range(x + row0*row_bytes, x + min(row0 + rows_per_block, nrows_x)*row_bytes, tid, MUSE_WARPS*WARP_SIZE);
    }
    ggml_cuda_pdl_sync();

    float scale = 1.0f;
    if (threadIdx.y == 0 && threadIdx.x < rows_per_block && p.scale[m] != nullptr) {
        scale = *p.scale[m];
    }

    float tmp[ncols_dst][rows_per_block] = {{0.0f}};
    const int kqs = vdr*(tid % (qi/vdr));
    for (int kbx = tid/(qi/vdr); kbx < nblocks; kbx += blocks_per_iter) {
        const int kby = kbx*(qk/QK8_1);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                if constexpr (type == GGML_TYPE_NVFP4) {
                    tmp[j][i] += vec_dot_nvfp4_q8_1(x, &y[j*stride_col_y + kby], (row0 + i)*nblocks + kbx, kqs);
                } else {
                    tmp[j][i] += vec_dot_q4_K_q8_1(x, &y[j*stride_col_y + kby], (row0 + i)*nblocks + kbx, kqs);
                }
            }
        }
    }
    // [TAG_EARLY_NEXT]
    ggml_cuda_pdl_lc();

    __shared__ float tmp_shared[MUSE_WARPS - 1][ncols_dst][rows_per_block][WARP_SIZE];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_block; ++i) {
                tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
    float * dst = p.dst[m] + row0;
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_block; ++i) {
#pragma unroll
            for (int l = 0; l < MUSE_WARPS - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = i == 0 ? warp_reduce_sum<WARP_SIZE, true>(tmp[j][i]) : warp_reduce_sum<WARP_SIZE>(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < nrows_x) {
                dst[j*p.stride_col_dst[m] + i] = type == GGML_TYPE_NVFP4 ? tmp[j][i]*scale : tmp[j][i];
            }
        }
    }
}

static void muse_op_products(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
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
    ggml_cuda_products p;
    const int nblocks = ggml_cuda_products_init(p, nodes, n, n_rows == 1 ? 1 : 2);
    const uint32_t early = ggml_cuda_early_load_blocks(nodes[0]->src[0], nullptr, nullptr, nodes[0]);
    const auto launch = [&](auto kernel) {
        const ggml_cuda_kernel_launch_params params(dim3(nblocks), dim3(WARP_SIZE, MUSE_WARPS), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, params, p, (const block_q8_1 *) rows, (int) ne0, (int) (ne0_pad/QK8_1), early);
    };
    const bool nvfp4 = nodes[0]->src[0]->type == GGML_TYPE_NVFP4;
    switch (n_rows) {
        case 1: launch(nvfp4 ? muse_products<GGML_TYPE_NVFP4, 1> : muse_products<GGML_TYPE_Q4_K, 1>); break;
        case 2: launch(nvfp4 ? muse_products<GGML_TYPE_NVFP4, 2> : muse_products<GGML_TYPE_Q4_K, 2>); break;
        case 3: launch(nvfp4 ? muse_products<GGML_TYPE_NVFP4, 3> : muse_products<GGML_TYPE_Q4_K, 3>); break;
        default: GGML_ABORT("fatal error");
    }
}

static int muse_try_products(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    ggml_tensor * const * nodes = cgraph->nodes + i;
    if (muse_join_off() || !muse_is_product(nodes[0])) {
        return 0;
    }
    const ggml_tensor * x      = nodes[0]->src[1];
    const int64_t       n_rows = x->ne[1];
    const bool          nv8    = n_rows > 24 && ggml_cuda_nv8_supported(nodes[0]);
    const bool          copy   = n_rows > 24 && !nv8 && ggml_cuda_copy_rows_supported(nodes[0]);
    const bool          flow   = n_rows > 24 && !nv8 && !copy && ggml_cuda_q4_flow_supported(nodes[0]);
    if (n_rows > 24 && !nv8 && !copy && !flow) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const bool dp4a = ggml_cuda_dp4a_supported(nodes[0]);
    const bool few = !dp4a && !nv8 && !copy && !flow && ggml_cuda_should_use_mmq_few(nodes[0]->src[0], x, nullptr, nodes[0], cc);
    if (!dp4a && !nv8 && !copy && !flow && !few && (n_rows > 3 || !ggml_cuda_should_use_mmvq(nodes[0]->src[0]->type, cc, n_rows))) {
        return 0;
    }
    int n = 1;
    for (; n < MUSE_MAX_PRODUCTS && i + n < cgraph->n_nodes; ++n) {
        const ggml_tensor * t = nodes[n];
        if (!muse_is_product(t) || t->src[1] != x || !muse_same_kind(t, nodes[0]) || (dp4a ? !ggml_cuda_dp4a_supported(t) : nv8 ? !ggml_cuda_nv8_supported(t) : copy ? !ggml_cuda_copy_rows_supported(t) : flow ? !ggml_cuda_q4_flow_supported(t) : ggml_cuda_should_use_mmq_few(t->src[0], x, nullptr, t, cc) != few)) {
            break;
        }
    }
    // one row, copy-rows and q4-flow: another kernel joins gate and up with the SwiGLU
    if (n < 2 || (n == 2 && (n_rows == 1 || copy || flow) && i + 2 < cgraph->n_nodes && nodes[2]->op == GGML_OP_GLU) || (few && !ggml_cuda_mul_mat_q_few_joined_ok(nodes, n))) {
        return 0;
    }
    // the rows of x converted, they lie next to the node that computed x
    const ggml_tensor * scratch = ggml_cuda_convert_scratch((x->op == GGML_OP_VIEW || x->op == GGML_OP_RESHAPE) && x->view_src != nullptr ? x->view_src : x);
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_tensors_overlap(nodes[k], x) || (scratch != nullptr && ggml_cuda_tensors_overlap(nodes[k], scratch))) {
            return 0;
        }
        for (int l = 0; l < k; ++l) {
            if (ggml_cuda_tensors_overlap(nodes[k], nodes[l])) {
                return 0;
            }
        }
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: join-products: matmuls that read the same rows are one job\n");
    }
    if (dp4a) {
        ggml_cuda_mul_mat_q_dp4a(*ctx, nodes, n);
    } else if (nv8) {
        ggml_cuda_op_mul_mat_nv8(*ctx, nodes, n);
    } else if (copy) {
        ggml_cuda_mul_mat_q_copy(*ctx, nodes, n);
    } else if (flow) {
        ggml_cuda_op_mul_mat_q4_flow(*ctx, nodes, n);
    } else if (few) {
        ggml_cuda_mul_mat_q_few_joined(*ctx, nodes, n);
    } else {
        muse_op_products(*ctx, nodes, n);
    }
    return n - 1;
}

int ggml_cuda_try_fuse_muse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || !ggml_cuda_icepick_card(ggml_cuda_info().devices[ctx->device].cc) ||
            !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    return muse_try_products(ctx, cgraph, i);
}
