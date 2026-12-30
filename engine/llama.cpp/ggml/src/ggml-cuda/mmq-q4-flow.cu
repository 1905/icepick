#include "mmq-q4-flow.cuh"
#include "mmq-q4-flow-kernel.cuh"
#include "mmq-q4-int8-kernel.cuh"
#include "fusion.cuh"
#include "muse.cuh"
#include "../ggml-icepick.h"

#include <algorithm>

static_assert(Q4F_NSEG == MUSE_MAX_PRODUCTS && Q4I_NSEG == MUSE_MAX_PRODUCTS, "a joined job has as many matrices as the kernels can take");
static_assert(Q4F_K == Q4I_K && Q4F_I == Q4I_I, "both kernels take the same matrices");
static_assert(Q4I_I == 128 && 256 % Q4I_K == 0, "the matrices of nv8-flow are whole tiles of 128 rows and steps of 256 values");

// whether a job takes the int8 kernel: all, or only gate and up with their SwiGLU
static bool q4_int8_on(const bool has_gate) {
    static const bool all = icepick_on("q4-int8"), glu = icepick_on("q4-int8-glu");
    return all || (glu && has_gate);
}

static bool q4_flow_is_weight(const ggml_tensor * t) {
    const ggml_tensor * root = t->view_src ? t->view_src : t;
    return root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);
}

bool ggml_cuda_q4_flow_supported(const ggml_tensor * mm) {
    static const bool on = icepick_on("q4-flow") || q4_int8_on(true);
    if (!on || mm->op != GGML_OP_MUL_MAT || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    return w->type == GGML_TYPE_Q4_K && x->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 && ggml_is_matrix(w) && ggml_is_matrix(x) && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
        ggml_is_contiguous(mm) && x->ne[1] >= 256 && x->ne[1] <= 8192 && w->ne[0] % (Q4F_K*Q4F_KO) == 0 && w->ne[0] < (1 << 17) && w->ne[1] % Q4F_I == 0 && w->ne[1] < (1 << 20) &&
        q4_flow_is_weight(w) && ggml_cuda_is_aligned(w, 16) && ggml_cuda_is_aligned(x, 16) && ggml_cuda_is_aligned(mm, 16) && ggml_get_src_scale(mm, 0) == nullptr &&
        ggml_get_src_scale(mm, 1) == nullptr && ggml_get_op_params_i32(mm, 1) == GGML_HINT_NONE;
}

// the matrices of a job. With a gate: one, and dst = silu(gate x)*(w[0] x)
struct q4_flow_job {
    const ggml_tensor * src1;
    int                 n;
    const ggml_tensor * w[MUSE_MAX_PRODUCTS];
    const ggml_tensor * gate;
    ggml_tensor       * dst[MUSE_MAX_PRODUCTS];
};

// nunit: stages that are not cut
template <typename params_t>
static int q4_flow_fill(params_t & p, const q4_flow_job & job, const int J, const int nunit, const int nsm) {
    p = {};
    int tiles = 0;
    for (int k = 0; k < MUSE_MAX_PRODUCTS; ++k) {
        if (k < job.n) {
            GGML_ASSERT(job.w[k]->nb[1] == job.w[0]->nb[1]);
            p.w[k]      = (const char *) job.w[k]->data;
            p.dst[k]    = (float *) job.dst[k]->data;
            p.stride[k] = (int) (job.dst[k]->nb[1]/sizeof(float));
            tiles += (int) (job.w[k]->ne[1]/(job.gate ? Q4F_I/2 : Q4F_I));
        }
        p.end[k] = tiles;
    }
    p.w_gate    = job.gate ? (const char *) job.gate->data : nullptr;
    p.row_bytes = job.w[0]->nb[1];
    p.nstages   = (int) (job.src1->ne[0]/Q4F_K);
    p.ncols     = (int) job.src1->ne[1];
    p.ntj       = (p.ncols + J - 1)/J;
    p.nteams    = (int) std::min<int64_t>(std::max(1, nsm/p.ntj), int64_t(tiles)*(p.nstages/nunit));
    return p.nteams*p.ntj;
}

// NV: NVFP4 weights, else Q4_K
template <int J, bool NV>
static void launch_int8(ggml_backend_cuda_context & ctx, const q4_flow_job & job) {
    q4i_params p;
    const int nblocks = q4_flow_fill(p, job, J, 1, ggml_cuda_info().devices[ctx.device].nsm);
    for (int k = 0; k < job.n; ++k) {
        const ggml_tensor * scale = NV ? ggml_get_src_scale(job.dst[k], 0) : nullptr;
        p.scale[k] = scale ? (const float *) scale->data : nullptr;
    }
    ggml_cuda_pool_alloc<char>  y   (ctx.pool(), size_t(p.ntj)*p.nstages*q4i_nbytes_y(J));
    ggml_cuda_pool_alloc<float> part(ctx.pool(), size_t(nblocks)*Q4I_I*J);
    ggml_cuda_pool_alloc<int>   flag(ctx.pool(), size_t(nblocks)*Q4I_NW);
    p.y    = y.get();
    p.part = part.get();
    p.flag = flag.get();
    ggml_cuda_kernel_launch(quantize_q4_int8<J>, ggml_cuda_kernel_launch_params(dim3(p.ntj*J/8, (p.nstages + Q4I_QSTAGES - 1)/Q4I_QSTAGES), dim3(256), 0, ctx.stream()),
        (const float *) job.src1->data, (int) job.src1->ne[0], y.get(), p.nstages, p.ncols, p.flag, nblocks*Q4I_NW);
    const int nbytes_shared = q4i_nbytes_shared(J);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q4_int8<J, 0, NV>), nbytes_shared);
    ggml_cuda_kernel_launch(mul_mat_q4_int8<J, 0, NV>, ggml_cuda_kernel_launch_params(dim3(nblocks), dim3(Q4I_NW*32), nbytes_shared, ctx.stream()), p);
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: %s: prompt blocks times %s weights as int8\n", NV ? "nv-int8" : "q4-int8", NV ? "NVFP4" : "Q4_K");
    }
}

template <bool NV>
static void launch_int8(ggml_backend_cuda_context & ctx, const q4_flow_job & job) {
    // the tile that computes fewer columns behind the last one, the wide one if both are equal
    const int64_t n = job.src1->ne[1];
    if ((n + 255)/256*256 <= (n + 127)/128*128) {
        launch_int8<256, NV>(ctx, job);
    } else {
        launch_int8<128, NV>(ctx, job);
    }
}

static void launch_q4_flow(ggml_backend_cuda_context & ctx, const q4_flow_job & job) {
    if (q4_int8_on(job.gate != nullptr)) {
        launch_int8<false>(ctx, job);
        return;
    }
    constexpr int J = 128;
    q4f_params p;
    const int    nblocks = q4_flow_fill(p, job, J, Q4F_KO, ggml_cuda_info().devices[ctx.device].nsm);
    const size_t nbytes  = size_t(p.ntj)*p.nstages*q4f_nbytes_y(J);
    ggml_cuda_pool_alloc<char>  y   (ctx.pool(), nbytes + size_t(p.ntj)*(p.nstages/Q4F_KO)*q4f_nbytes_o(J));
    ggml_cuda_pool_alloc<float> part(ctx.pool(), size_t(nblocks)*Q4F_I*J);
    ggml_cuda_pool_alloc<int>   flag(ctx.pool(), size_t(nblocks)*Q4F_NW);
    p.y    = y.get();
    p.o    = y.get() + nbytes;
    p.part = part.get();
    p.flag = flag.get();
    ggml_cuda_kernel_launch(quantize_q4_flow<J>, ggml_cuda_kernel_launch_params(dim3(p.ntj*J/8, p.nstages/Q4F_KO), dim3(256), 0, ctx.stream()),
        (const float *) job.src1->data, (int) job.src1->ne[0], y.get(), y.get() + nbytes, p.nstages, p.ncols, p.flag, nblocks*Q4F_NW);
    const int nbytes_shared = q4f_nbytes_shared(J);
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q4_flow<J>, nbytes_shared);
    ggml_cuda_kernel_launch(mul_mat_q4_flow<J>, ggml_cuda_kernel_launch_params(dim3(nblocks), dim3(Q4F_NW*32), nbytes_shared, ctx.stream()), p);
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: q4-flow: prompt blocks times Q4_K weights\n");
    }
}

static q4_flow_job q4_flow_products(ggml_tensor * const * nodes, const int n) {
    GGML_ASSERT(n >= 1 && n <= MUSE_MAX_PRODUCTS);
    q4_flow_job job = { nodes[0]->src[1], n, {}, nullptr, {} };
    for (int k = 0; k < n; ++k) {
        GGML_ASSERT(nodes[k]->src[1] == job.src1);
        job.w[k]   = nodes[k]->src[0];
        job.dst[k] = nodes[k];
    }
    return job;
}

void ggml_cuda_op_mul_mat_q4_flow(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    launch_q4_flow(ctx, q4_flow_products(nodes, n));
}

bool ggml_cuda_op_mul_mat_nv_int8(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, const int n) {
    static const bool on = icepick_on("nv-int8");
    const int64_t n_rows = nodes[0]->src[1]->ne[1];
    if (!on || n_rows < 256 || n_rows > 8192) { // nv8-rows brings steps while writing here too, they keep their bits
        return false;
    }
    launch_int8<true>(ctx, q4_flow_products(nodes, n));
    return true;
}

bool ggml_cuda_mul_mat_q4_flow_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * src1, ggml_tensor * glu, const ggml_cuda_mm_fusion_args_host & fusion) {
    // glu: src[0] is the matmul with gate, src[1] the one with up
    if (glu->op != GGML_OP_GLU || glu->src[1] == nullptr || glu->src[0]->src[0] != gate || glu->src[1]->src[0] != up || glu->src[1]->src[1] != src1 || glu->src[0]->src[1] != src1 ||
            glu->type != GGML_TYPE_F32 || fusion.glu_op != GGML_GLU_OP_SWIGLU || !ggml_cuda_q4_flow_supported(glu->src[0]) || !ggml_cuda_q4_flow_supported(glu->src[1]) ||
            !ggml_is_contiguous(glu) || !ggml_cuda_is_aligned(glu, 16)) {
        return false;
    }
    launch_q4_flow(ctx, { src1, 1, { up }, gate, { glu } });
    return true;
}
