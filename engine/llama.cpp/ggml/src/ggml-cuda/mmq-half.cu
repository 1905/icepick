#include "mmq-half.cuh"
#include "mmq-half-kernel.cuh"
#include "fusion.cuh"
#include "../ggml-icepick.h"

#include <algorithm>
#include <climits>
#include <type_traits>
#include <vector>

bool ggml_cuda_experts_half_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    // rounds in another way than mul_mat_q. Switch it off with ICEPICK_OFF=experts-half
    static const bool off = icepick_off("experts-half");
    if (off || !ids || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_BLACKWELL) {
        return false;
    }
    const bool    glu   = fusion && fusion->gate;
    const int     i_dst = glu ? EXH_I/2 : EXH_I;
    const int64_t k     = src0->ne[0];
    if (fusion && (!glu || fusion->x_scale || fusion->gate_scale || fusion->shared_dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && !(src0->type == GGML_TYPE_Q6_K && !glu)) {
        return false;
    }
    if ((k != 512 && k != 1024 && k != 2048) || src0->ne[1] % i_dst != 0 || src0->ne[1] > INT_MAX/2 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) || (glu && !ggml_is_contiguous(fusion->gate))) {
        return false;
    }
    for (const void * w : { src0->data, glu ? fusion->gate->data : src0->data }) {
        if ((uintptr_t) w % 16 != 0) {
            return false;
        }
    }
    const int64_t n_used = ids->ne[0];
    if (src0->ne[2] > 2048 || ids->nb[1] % sizeof(int32_t) != 0) { // exh_plan counts in shared memory
        return false;
    }
    // us per 1,024 tokens on the RTX 5090 with blocks of 1,024 / 2,048 / 4,096 tokens, before and after: gate and up Q4_K 313 -> 341, 253 -> 239, 220 -> 186,
    // Q5_K 379 -> 363, 268 -> 247, 226 -> 192, down Q6_K 264 -> 255, 211 -> 171, 166 -> 132, Q5_K 222 -> 223, 180 -> 155, 140 -> 122
    constexpr int64_t least = 1536; // tokens
    return src1->ne[2] >= least && src1->ne[2]*n_used >= 8*256 && src1->ne[3] == 1 && ggml_is_contiguous(src1) && (src1->ne[1] == 1 || src1->ne[1] == n_used) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) &&
        dst->nb[2] == dst->nb[1]*n_used && dst->nb[1] == ggml_row_size(dst->type, dst->ne[0]);
}

static void launch_rows(const exh_rows_params & r, const ggml_type type, const bool i8, cudaStream_t stream) {
    if (i8) {
        constexpr int nthreads = 512;
        const int64_t n_blocks = (int64_t(r.n_rows)*(r.k/128) + nthreads/32 - 1)/(nthreads/32);
        if (type == GGML_TYPE_F32) {
            exh_rows_i8<float><<<n_blocks, nthreads, 0, stream>>>(r);
        } else {
            exh_rows_i8<nv_bfloat16><<<n_blocks, nthreads, 0, stream>>>(r);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int nthreads = std::max(256, r.k/8), per_block = nthreads/(r.k/8), n_blocks = (r.n_rows + per_block - 1)/per_block;
    if (type == GGML_TYPE_F32) {
        exh_rows<float><<<n_blocks, nthreads, nthreads/32*sizeof(float), stream>>>(r);
    } else {
        exh_rows<nv_bfloat16><<<n_blocks, nthreads, nthreads/32*sizeof(float), stream>>>(r);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type, bool has_fusion, typename dst_t>
static void launch_experts_half(const exh_params & p, const int n_blocks, cudaStream_t stream, const bool use_i8, const bool use_sum = false) {
    const auto go = [&](auto i8_, auto sum_) {
    constexpr bool i8 = decltype(i8_)::value, sum = decltype(sum_)::value;
    constexpr int nbytes = exh_nbytes_shared<type>();
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_experts_half<type, has_fusion, dst_t, i8, sum>), nbytes);
    mul_mat_experts_half<type, has_fusion, dst_t, i8, sum><<<n_blocks, (EXH_NW + EXH_NL)*32, nbytes, stream>>>(p);
    };
    if constexpr (!has_fusion && std::is_same_v<dst_t, float>) {
        if (use_sum) {
            use_i8 ? go(std::true_type(), std::true_type()) : go(std::false_type(), std::true_type());
            return;
        }
    }
    GGML_ASSERT(!use_sum);
    use_i8 ? go(std::true_type(), std::false_type()) : go(std::false_type(), std::false_type());
}

void ggml_cuda_experts_half(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, cudaStream_t stream, const ggml_tensor * shares, ggml_tensor * dst_sum) {
    const bool    glu    = fusion && fusion->gate;
    const int64_t k      = src0->ne[0];
    const int64_t n_rows = src1->ne[1]*src1->ne[2];

    const int64_t n_ids  = ids->ne[0]*ids->ne[1], n_experts = src0->ne[2];

    ggml_cuda_pool_alloc<uint16_t>                  rows   (ctx.pool(), n_rows*k);
    static const bool i8 = icepick_on("experts-i8"); // the error is about twice today's, see mmq-half-kernel.cuh
    ggml_cuda_pool_alloc<float>                     scale  (ctx.pool(), n_rows*(k/128));
    ggml_cuda_pool_alloc<int32_t>                   ids_dst(ctx.pool(), n_ids);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles  (ctx.pool(), n_ids/EXH_J + n_experts);
    ggml_cuda_pool_alloc<int>                       count  (ctx.pool(), 2);

    const exh_plan_params l = { (const int32_t *) ids->data, (int) (ids->nb[1]/sizeof(int32_t)), (int) ids->ne[1], (int) ids->ne[0], (int) n_experts, ids_dst.get(), tiles.get(), count.get(),
        dst->data, dst_sum ? 0 : (int) dst->ne[0], (int64_t) (dst->nb[1]/ggml_type_size(dst->type)) }; // nobody reads dst if there is a sum
    if (dst->type == GGML_TYPE_F32) {
        exh_plan<float><<<1, 1024, 3*n_experts*sizeof(int), stream>>>(l);
    } else {
        exh_plan<nv_bfloat16><<<1, 1024, 3*n_experts*sizeof(int), stream>>>(l);
    }
    launch_rows({ src1->data, k, rows.get(), scale.get(), (int) n_rows, (int) k }, src1->type, i8, stream);

    const int64_t n_tokens = ids->ne[1];
    ggml_cuda_pool_alloc<float> factor(ctx.pool()), unit(ctx.pool());
    exh_sum_params u = {};
    if (dst_sum) {
        u.y_scale    = scale.get();
        u.n_scales   = i8 ? k/128 : 1;
        u.to_max     = i8 ? 127.0f : 128.0f;
        u.shares     = (const float *) shares->data;
        u.factor     = factor.alloc(n_ids);
        u.unit       = unit.alloc(n_tokens);
        u.dst        = (float *) dst_sum->data;
        u.stride_dst = dst_sum->nb[1]/sizeof(float);
        u.n_dst      = dst_sum->ne[0];
        u.n_used     = ids->ne[0];
        u.n_tokens   = n_tokens;
        exh_units<<<(n_tokens + 7)/8, 256, 0, stream>>>(u);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemsetAsync(dst_sum->data, 0, ggml_nbytes(dst_sum), stream));
    }

    exh_params p = {};
    p.factor       = u.factor;
    p.n_used       = ids->ne[0];
    p.x            = (const char *) src0->data;
    p.x_gate       = glu ? (const char *) fusion->gate->data : nullptr;
    p.y            = rows.get();
    p.y_scale      = scale.get();
    p.ids_dst      = ids_dst.get();
    p.tiles        = tiles.get();
    p.n_tiles      = count.get();
    p.next         = count.get() + 1;
    p.dst          = dst_sum ? dst_sum->data : dst->data;
    p.row_bytes    = src0->nb[1];
    p.expert_bytes = src0->nb[2];
    p.k            = k;
    p.nti          = src0->ne[1]/(glu ? EXH_I/2 : EXH_I);
    p.row_div      = src1->ne[1] == 1 ? ids->ne[0] : 1;
    p.stride_dst   = dst_sum ? u.stride_dst : (int64_t) (dst->nb[1]/ggml_type_size(dst->type));
    p.glu_op       = glu ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    p.glu_limit    = glu ? fusion->glu_limit : 0.0f;

    const int  nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const bool f32 = dst->type == GGML_TYPE_F32;
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            glu ? f32 ? launch_experts_half<GGML_TYPE_Q4_K, true,  float>(p, nsm, stream, i8) : launch_experts_half<GGML_TYPE_Q4_K, true,  nv_bfloat16>(p, nsm, stream, i8)
                : f32 ? launch_experts_half<GGML_TYPE_Q4_K, false, float>(p, nsm, stream, i8, dst_sum != nullptr) : launch_experts_half<GGML_TYPE_Q4_K, false, nv_bfloat16>(p, nsm, stream, i8);
            break;
        case GGML_TYPE_Q5_K:
            glu ? f32 ? launch_experts_half<GGML_TYPE_Q5_K, true,  float>(p, nsm, stream, i8) : launch_experts_half<GGML_TYPE_Q5_K, true,  nv_bfloat16>(p, nsm, stream, i8)
                : f32 ? launch_experts_half<GGML_TYPE_Q5_K, false, float>(p, nsm, stream, i8, dst_sum != nullptr) : launch_experts_half<GGML_TYPE_Q5_K, false, nv_bfloat16>(p, nsm, stream, i8);
            break;
        case GGML_TYPE_Q6_K:
            f32 ? launch_experts_half<GGML_TYPE_Q6_K, false, float>(p, nsm, stream, i8, dst_sum != nullptr) : launch_experts_half<GGML_TYPE_Q6_K, false, nv_bfloat16>(p, nsm, stream, i8);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
    if (dst_sum) {
        exh_units_end<<<n_tokens, 256, 0, stream>>>(u);
        CUDA_CHECK(cudaGetLastError());
        static bool logged_sum = false;
        if (!logged_sum) {
            logged_sum = true;
            GGML_LOG_INFO("icepick: prompt blocks use the experts-sum kernels\n");
        }
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: prompt blocks use the experts-half kernel\n");
    }
}

int ggml_cuda_try_fuse_experts_sum(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    // rounds in another way: sums of integers in place of FP32. Switch it off with ICEPICK_OFF=experts-sum
    static const bool off = icepick_off("experts-sum");
    ggml_tensor * down = cgraph->nodes[i];
    if (off || down->op != GGML_OP_MUL_MAT_ID || i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL || down->type != GGML_TYPE_F32 || ggml_get_src_scale(down, 0) ||
            !ggml_cuda_experts_half_supported(down->src[0], down->src[1], down->src[2], down, nullptr)) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match m;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, m) || m.experts != down || m.expert_scale != nullptr || m.dst->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * ids = down->src[2];
    if (down->ne[0] % 4 != 0 || m.weights->ne[1] != ids->ne[0] || m.weights->ne[2] != ids->ne[1] || !ggml_is_contiguous(m.weights) || m.dst->ne[1] != ids->ne[1] ||
            (uintptr_t) m.dst->data % 16 != 0 || down->src[1]->ne[1] != ids->ne[0]) {
        return 0;
    }
    // only the sum may be read by others
    std::vector<ggml_op> ops;
    const int last = i + m.node_count;
    for (int j = i; j <= last; ++j) {
        ops.push_back(cgraph->nodes[j]->op);
    }
    if (ops.size() > 31 || !ggml_can_fuse_subgraph(cgraph, i, (int) ops.size(), ops.data(), &last, 1)) {
        return 0;
    }
    // dst may have the memory of the ids, the inputs or the shares: the jobs that read them have ended before the one that writes to dst starts
    ggml_cuda_experts_half(*ctx, down->src[0], down->src[1], ids, down, nullptr, ctx->stream(), m.weights, m.dst);
    return m.node_count;
}
