#include "common-context.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "icepick-cards.cuh"
#include "mmq.cuh"
#include "qwen4-prompt.cuh"
#include "unary.cuh"
#include "qwen4-prompt-kernel.cuh"

#include "../ggml-icepick.h"

#include <algorithm>
#include <climits>
#include <mutex>
#include <vector>

static bool qwen4_prompt_off() {
    static const bool off = icepick_off("prompt-mixer");
    return off;
}

// written for Blackwell, see icepick-cards.cuh for Ampere and Ada
static bool qwen4_prompt_device_ok(const ggml_backend_cuda_context * ctx) {
    return ggml_cuda_icepick_card(ggml_cuda_info().devices[ctx->device].cc);
}

// the launches here do not raise the limit of the shared memory of a kernel, it is 48 KiB on all cards
static_assert(sizeof(qwen4_prompt_mix_shared) <= 48*1024 && MMQ_RING_NSTAGES*(QWEN4_P_DOWN_TILE + QWEN4_P_DOWN_MID)*MMQ_RING_STRIDE <= 48*1024 &&
    QWEN4_P_HC*QWEN4_P_NORM_THREADS/WARP_SIZE*sizeof(float) <= 48*1024, "too much shared memory");

static bool qwen4_prompt_is_f32(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

// t is src or a reshape of all of it
static bool qwen4_prompt_is_whole(const ggml_tensor * t, const ggml_tensor * src) {
    return t == src || (t->view_src == src && t->view_offs == 0 && ggml_is_contiguous(t) && ggml_is_contiguous(src) && ggml_nelements(t) == ggml_nelements(src));
}

// [SIGMOID -> SCALE -> DSV4_HC_POST ->] RMS_NORM -> MUL(gamma) -> MUL_MAT(down) -> SCALE -> SILU of the first 256 columns -> MUL_MAT(up) -> DSV4_HC_PRE
struct qwen4_prompt_match {
    ggml_tensor * sigmoid = nullptr; // nullptr: the mixer has no residual update in front
    ggml_tensor * scale   = nullptr;
    ggml_tensor * post    = nullptr;
    ggml_tensor * norm    = nullptr;
    ggml_tensor * mul     = nullptr;
    ggml_tensor * down    = nullptr;
    ggml_tensor * lo      = nullptr; // other nodes read it too
    ggml_tensor * silu    = nullptr;
    ggml_tensor * up      = nullptr;
    ggml_tensor * pre     = nullptr;
};

// returns the number of nodes after i, or 0
static int qwen4_prompt_match_mixer(const ggml_cgraph * cgraph, const int i, qwen4_prompt_match & m) {
    const ggml_tensor * first = cgraph->nodes[i];
    const bool has_post = first->op == GGML_OP_UNARY && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_DSV4_HC_POST;
    if (!has_post && first->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    int j = i;
    std::vector<int>     idxs = { i };
    std::vector<int>     outs;
    std::vector<ggml_op> ops  = { first->op };
    const auto next = [&]() -> ggml_tensor * {
        do {
            if (++j >= cgraph->n_nodes) {
                return nullptr;
            }
            idxs.push_back(j);
            ops.push_back(cgraph->nodes[j]->op);
        } while (ggml_cuda_is_view_or_noop(cgraph->nodes[j]));
        return cgraph->nodes[j];
    };
    const auto next_is = [&](ggml_tensor *& t, const ggml_op op) {
        t = next();
        return t != nullptr && t->op == op;
    };

    if (has_post) {
        m.sigmoid = cgraph->nodes[i];
        if (ggml_get_unary_op(m.sigmoid) != GGML_UNARY_OP_SIGMOID ||
                !next_is(m.scale, GGML_OP_SCALE) || m.scale->src[0] != m.sigmoid || ggml_get_op_params_f32(m.scale, 1) != 0.0f ||
                !next_is(m.post, GGML_OP_DSV4_HC_POST) || m.post->src[2] != m.scale || m.post->src[3] != nullptr) {
            return 0;
        }
        outs.push_back(j);
        if (!next_is(m.norm, GGML_OP_RMS_NORM) || m.norm->src[0] != m.post) {
            return 0;
        }
    } else {
        m.norm = cgraph->nodes[i];
    }
    if (!next_is(m.mul,  GGML_OP_MUL)     || m.mul->src[0] != m.norm || m.mul->src[1] == m.norm ||
        !next_is(m.down, GGML_OP_MUL_MAT) || !qwen4_prompt_is_whole(m.down->src[1], m.mul) ||
        !next_is(m.lo,   GGML_OP_SCALE)   || m.lo->src[0] != m.down) {
        return 0;
    }
    outs.push_back(j);
    if (!next_is(m.silu, GGML_OP_UNARY) || ggml_get_unary_op(m.silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }
    const ggml_tensor * lo_view = m.silu->src[0];
    if ((lo_view != m.lo && (lo_view->view_src != m.lo || lo_view->view_offs != 0 || lo_view->nb[1] != m.lo->nb[1])) || m.lo->view_src != nullptr ||
        !next_is(m.up,  GGML_OP_MUL_MAT)     || m.up->src[1] != m.silu ||
        !next_is(m.pre, GGML_OP_DSV4_HC_PRE) || ggml_get_op_params_i32(m.pre, 1) == 0 ||
        !qwen4_prompt_is_whole(m.pre->src[0], m.mul) || !qwen4_prompt_is_whole(m.pre->src[1], m.up)) {
        return 0;
    }
    outs.push_back(j);

    const ggml_tensor * residual = m.norm->src[0];
    const ggml_tensor * gamma    = m.mul->src[1];
    const ggml_tensor * w_down   = m.down->src[0];
    const ggml_tensor * w_up     = m.up->src[0];
    const int64_t       n        = m.pre->ne[1];
    for (const ggml_tensor * t : { residual, gamma, (const ggml_tensor *) m.mul, (const ggml_tensor *) m.down, (const ggml_tensor *) m.lo, lo_view, (const ggml_tensor *) m.pre }) {
        if (!qwen4_prompt_is_f32(t) || t->ne[3] != 1) {
            return 0;
        }
    }
    if (!ggml_cuda_is_prompt_block(n) || n > UINT16_MAX || !ggml_is_matrix(m.pre) || m.pre->ne[0] != QWEN4_P_EMBD ||
            residual->ne[0] != QWEN4_P_EMBD || residual->ne[1] != QWEN4_P_HC || residual->ne[2] != n || !ggml_are_same_shape(residual, m.mul) ||
            !ggml_is_matrix(gamma) || gamma->ne[0] != QWEN4_P_EMBD || gamma->ne[1] != QWEN4_P_HC ||
            m.pre->src[0]->ne[0] != QWEN4_P_EMBD || m.pre->src[0]->ne[1] != QWEN4_P_HC || m.pre->src[1]->ne[0] != QWEN4_P_EMBD || m.pre->src[1]->ne[1] != QWEN4_P_HC) {
        return 0;
    }
    if (w_down->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w_down) || !ggml_is_contiguous(w_down) || w_down->ne[0] != QWEN4_P_HC*QWEN4_P_EMBD ||
            w_down->ne[1] < QWEN4_P_LO || w_down->ne[1] % 4 != 0 || !ggml_is_matrix(m.down) || m.down->ne[1] != n || !ggml_is_matrix(m.lo) || lo_view->ne[0] != QWEN4_P_LO ||
            w_up->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(w_up) || !ggml_is_contiguous(w_up) || w_up->ne[0] != QWEN4_P_LO || w_up->ne[1] != QWEN4_P_HC*QWEN4_P_EMBD) {
        return 0;
    }
    if (has_post) {
        const ggml_tensor * x       = m.post->src[0];
        const ggml_tensor * old     = m.post->src[1];
        const ggml_tensor * weights = m.sigmoid->src[0];
        if (!qwen4_prompt_is_f32(x) || !qwen4_prompt_is_f32(old) || !qwen4_prompt_is_f32(weights) || !ggml_is_matrix(x) || x->ne[0] != QWEN4_P_EMBD || x->ne[1] != n ||
                !ggml_are_same_shape(old, m.post) || !ggml_is_matrix(weights) || weights->ne[0] != QWEN4_P_HC || weights->ne[1] != n) {
            return 0;
        }
    }
    return ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), outs.data(), (int) outs.size()) ? j - i : 0;
}

static bool qwen4_prompt_norm_gate_off() {
    static const bool off = icepick_off("prompt-norm-gate");
    return off;
}

static bool qwen4_prompt_gated_off() {
    static const bool off = icepick_off("prompt-gated");
    return off;
}

static bool qwen4_prompt_is_unary(const ggml_tensor * t, const ggml_unary_op op) {
    return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

bool ggml_cuda_qwen4_prompt_writes_rows(const ggml_tensor * node) {
    if (node->type != GGML_TYPE_F32) {
        return false;
    }
    switch (node->op) {
        case GGML_OP_DSV4_HC_PRE:
            return !qwen4_prompt_off() && node->ne[0] == QWEN4_P_EMBD && ggml_get_op_params_i32(node, 1) != 0;
        case GGML_OP_MUL:
            if (node->src[0]->op == GGML_OP_MUL && node->src[0]->src[0]->op == GGML_OP_RMS_NORM && qwen4_prompt_is_unary(node->src[1], GGML_UNARY_OP_SIGMOID)) {
                return !qwen4_prompt_norm_gate_off();
            }
            for (const ggml_tensor * src : { node->src[0], node->src[1] }) {
                if (qwen4_prompt_is_unary(src, GGML_UNARY_OP_SIGMOID) || qwen4_prompt_is_unary(src, GGML_UNARY_OP_SILU)) {
                    return !qwen4_prompt_gated_off();
                }
            }
            return false;
        case GGML_OP_GLU:
            return !qwen4_prompt_gated_off() && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU && node->src[1] != nullptr;
        default:
            return false;
    }
}

// the row length of the matmuls that read dst, or 0
static int64_t qwen4_prompt_reader_ne0(const ggml_tensor * dst) {
    const ggml_tensor * scratch = ggml_cuda_convert_scratch(dst);
    return scratch ? ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NE0) : 0;
}

static bool qwen4_prompt_parts_ahead() {
    static const bool on = !icepick_off("parts-ahead");
    return on;
}

static bool qwen4_prompt_round_fast() {
    static const bool on = !icepick_off("round-fast"); // as in quantize.cu, the same bits
    return on;
}

static void qwen4_prompt_log(const char * what, const bool rows) {
    static std::vector<const char *> logged; // by the address of the literal
    static std::mutex                mutex;
    std::lock_guard<std::mutex> lock(mutex);
    if (std::find(logged.begin(), logged.end(), what) == logged.end()) {
        logged.push_back(what);
        GGML_LOG_INFO("icepick: prompt blocks use the %s kernels%s\n", what, rows ? ", with the rows for the next matmuls" : "");
    }
}

bool ggml_cuda_qwen4_prompt_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * mul, const ggml_tensor * gate, ggml_tensor * out, const float eps) {
    constexpr int heads_per_block = 8;
    const int64_t nheads = x->ne[1];
    const int64_t n      = x->ne[2];
    // the caller has checked the types, the shapes and the alignment
    if (qwen4_prompt_norm_gate_off() || !qwen4_prompt_device_ok(&ctx) || !ggml_cuda_is_prompt_block(n) || n > UINT16_MAX || nheads % heads_per_block != 0 || x->ne[0] != QK8_1_MMQ) {
        return false;
    }
    const int64_t    ne0  = nheads*x->ne[0];
    block_q8_1_mmq * rows = qwen4_prompt_reader_ne0(out) == ne0 ? ggml_cuda_convert_dst_mmq_d4(ctx, out, ne0) : nullptr;

    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nheads/heads_per_block, n), dim3(WARP_SIZE, heads_per_block), 0, ctx.stream());
    ggml_cuda_kernel_launch(qwen4_prompt_norm_gate, params,
            (const float *) x->data, (const float *) mul->data, (const float *) gate->data, (float *) out->data, rows, (int) x->ne[0], eps, (int) nheads, (int) n,
            (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (x->nb[2]/sizeof(float)), (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), qwen4_prompt_round_fast());

    if (rows != nullptr) {
        ctx.convert_scratch_set(ggml_cuda_convert_scratch(out), ggml_nrows(out), ggml_cuda_type_mmq_d4(ne0));
    }
    qwen4_prompt_log("prompt-norm-gate", rows != nullptr);
    return true;
}

bool ggml_cuda_qwen4_prompt_gated(ggml_backend_cuda_context & ctx, const bool is_silu, const ggml_tensor * x, const ggml_tensor * g, ggml_tensor * dst) {
    if (qwen4_prompt_gated_off() || !qwen4_prompt_device_ok(&ctx)) {
        return false;
    }
    const auto    log2_of = [](const int64_t v) { int l = 0; while ((int64_t(1) << l) < v) { ++l; } return (int64_t(1) << l) == v ? l : -1; };
    const int64_t ne0     = qwen4_prompt_reader_ne0(dst);
    const int64_t n       = dst->ne[0];
    const int64_t nv      = ggml_nelements(dst);
    // only where the next matmul can read the rows. A row of dst has whole warps
    if (ne0 < MATRIX_ROW_PADDING || log2_of(ne0) < 0 || n % QK8_1_MMQ != 0 || log2_of(n) < 0 || nv % ne0 != 0 || !ggml_cuda_is_prompt_block(nv/ne0) || nv > INT_MAX ||
            !ggml_is_contiguous(dst) || !ggml_are_same_shape(x, dst) || !ggml_are_same_shape(g, dst) || (uintptr_t) dst->data % 16 != 0) {
        return false;
    }
    for (const ggml_tensor * t : { x, g }) {
        // the rows of all higher dimensions follow each other with the same stride
        if (!qwen4_prompt_is_f32(t) || !ggml_cuda_is_aligned(t, 16) || !ggml_is_contiguous_1(t)) {
            return false;
        }
        const bool in_place = t->data == dst->data && ggml_are_same_stride(t, dst);
        if (!in_place && ggml_cuda_tensors_overlap(t, dst)) {
            return false;
        }
    }
    block_q8_1_mmq * rows = ggml_cuda_convert_dst_mmq_d4(ctx, dst, ne0);
    if (rows == nullptr) {
        return false;
    }

    constexpr int nthreads = 256;
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3((nv/4 + nthreads - 1)/nthreads), dim3(nthreads), 0, ctx.stream());
    ggml_cuda_kernel_launch(is_silu ? qwen4_prompt_gated<true> : qwen4_prompt_gated<false>, params,
            (const float *) x->data, (const float *) g->data, (float *) dst->data, rows, (unsigned int) nv, log2_of(n), log2_of(ne0), (int) (nv/ne0),
            (int64_t) (x->nb[1]/sizeof(float)), (int64_t) (g->nb[1]/sizeof(float)), qwen4_prompt_round_fast());

    ctx.convert_scratch_set(ggml_cuda_convert_scratch(dst), ggml_nrows(dst), ggml_cuda_type_mmq_d4(ne0));
    qwen4_prompt_log("prompt-gated", true);
    return true;
}

void ggml_cuda_qwen4_prompt_optimize(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph) {
    static const bool off = icepick_off("hc-inplace");
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_DSV4_HC_POST) {
            // dsv4_hc_post and qwen4_prompt_norm read a value before the same thread writes it. The kernel for writing keeps the old residual
            const bool on = !off && qwen4_prompt_device_ok(ctx) && node->src[3] == nullptr && ggml_cuda_is_prompt_block(node->ne[2]);
            ggml_set_op_params_i32(node, 0, on ? 1 : 0);
        }
    }
}

// a Q8_0 matmul in parts, whose sums go to parts.data. Returns whether it was launched
static bool qwen4_prompt_launch_parts(ggml_backend_cuda_context & ctx, const char * w, const int64_t ne0, const int64_t n_rows, const int64_t row_bytes,
        const block_q8_1_mmq * rows, const int64_t n, ggml_cuda_pool_alloc<float> & data, qwen4_prompt_parts & parts) {
    const int     nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t nti    = (n_rows + MMQ_RING_TILE - 1)/MMQ_RING_TILE;
    const int64_t ntj    = (n      + MMQ_RING_TILE - 1)/MMQ_RING_TILE;
    mmq_ring_split split;
    if (nti*ntj > QWEN4_P_DOWN_MAX_TILES || row_bytes % 16 != 0 || (uintptr_t) w % 16 != 0 || !mmq_ring_get_split(split, n_rows, n, ne0, nsm)) {
        return false;
    }

    qwen4_prompt_down_params p = {};
    p.x         = w;
    p.y         = rows;
    p.n_rows    = n_rows;
    p.n_tokens  = n;
    p.nstages   = ne0/MMQ_RING_K;
    p.row_bytes = row_bytes;
    parts.ntj    = ntj;
    parts.ntiles = nti*ntj;
    const bool mid = ggml_cuda_mid_rows() && n > QWEN4_P_DOWN_TILE && n <= QWEN4_P_DOWN_MID; // one tile of 80 columns and not two of 64
    int n_blocks = 0, n_parts = 0;
    for (int t = 0; t < parts.ntiles; ++t) {
        parts.mask [t] = split.any ? split.mask[t] : 0;
        parts.first[t] = n_blocks;
        int np = 1;
        for (uint32_t m = parts.mask[t]; m != 0; m &= m - 1) {
            ++np;
        }
        const int ni = qwen4_prompt_down_tiles(std::min<int64_t>(MMQ_RING_TILE, n_rows - t/ntj*MMQ_RING_TILE));
        const int nj = qwen4_prompt_down_tiles(std::min<int64_t>(MMQ_RING_TILE, n      - t%ntj*MMQ_RING_TILE), mid ? QWEN4_P_DOWN_MID : QWEN4_P_DOWN_TILE);
        n_blocks += np*ni*nj;
        n_parts   = std::max(n_parts, np);
    }
    parts.data = data.alloc(n_parts*n*n_rows);
    p.parts    = parts;

    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(n_blocks), dim3(WARP_SIZE, 8), MMQ_RING_NSTAGES*(QWEN4_P_DOWN_TILE + (mid ? QWEN4_P_DOWN_MID : QWEN4_P_DOWN_TILE))*MMQ_RING_STRIDE, ctx.stream());
    ggml_cuda_kernel_launch(mid ? qwen4_prompt_down_mid : qwen4_prompt_down, params, p);
    return true;
}

bool ggml_cuda_qwen4_prompt_mul_mat_parts(ggml_backend_cuda_context & ctx, const char * w, const int64_t ne0, const int64_t n_rows, const int64_t row_bytes,
        const void * rows, const int64_t n, float * dst, const int64_t s_dst) {
    static const bool off = icepick_off("q8-parts");
    int log2_rows = 0;
    while ((int64_t(1) << log2_rows) < n_rows) {
        ++log2_rows;
    }
    // few rows with a short k: a kernel with whole tiles leaves most SMs without work (512 rows is faster in q8-ring on the RTX 5090)
    // with few columns also up to 2048 rows: mul_mat_q cuts k for them too, and needs a second job as well
    const bool mid = ggml_cuda_is_mid_block(n);
    if (off || !qwen4_prompt_device_ok(&ctx) || (mid ? ne0 < 512 || ne0 > 4096 || ne0 % 256 != 0 : ne0 != 2048) || n_rows < 64 || n_rows > (mid ? 2048 : 256) || (int64_t(1) << log2_rows) != n_rows || !ggml_cuda_is_prompt_block(n) ||
            (uintptr_t) dst % 16 != 0 || s_dst % 4 != 0) {
        return false;
    }
    ggml_cuda_pool_alloc<float> data(ctx.pool());
    qwen4_prompt_parts parts = {};
    if (!qwen4_prompt_launch_parts(ctx, w, ne0, n_rows, row_bytes, (const block_q8_1_mmq *) rows, n, data, parts)) {
        return false;
    }
    constexpr int nthreads = 256;
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3((n*n_rows/4 + nthreads - 1)/nthreads), dim3(nthreads), 0, ctx.stream());
    ggml_cuda_kernel_launch(qwen4_prompt_parts_ahead() ? qwen4_prompt_add_parts<true> : qwen4_prompt_add_parts<false>, params, parts, dst, (int) n_rows, log2_rows, (int) n, s_dst);
    qwen4_prompt_log("q8-parts", false);
    return true;
}

int ggml_cuda_try_fuse_qwen4_prompt(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, const int i) {
    if (qwen4_prompt_off() || (cgraph->nodes[i]->op != GGML_OP_UNARY && cgraph->nodes[i]->op != GGML_OP_RMS_NORM) || !qwen4_prompt_device_ok(ctx)) {
        return 0;
    }
    qwen4_prompt_match m;
    const int n_nodes = qwen4_prompt_match_mixer(cgraph, i, m);
    if (n_nodes == 0) {
        return 0;
    }
    const ggml_tensor * residual = m.norm->src[0]; // the new one
    const ggml_tensor * gamma    = m.mul->src[1];
    const ggml_tensor * w_down   = m.down->src[0];
    const ggml_tensor * w_up     = m.up->src[0];
    const ggml_tensor * x        = m.post ? m.post->src[0]    : nullptr;
    const ggml_tensor * old      = m.post ? m.post->src[1]    : residual;
    const ggml_tensor * weights  = m.post ? m.sigmoid->src[0] : nullptr;
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(m.pre);
    const int64_t       n        = m.pre->ne[1];

    // the outputs of a job must not overlap its inputs and what later jobs read. A value may take the place of the old one
    const auto apart         = [](const ggml_tensor * a, const ggml_tensor * b) { return a == nullptr || b == nullptr || !ggml_cuda_tensors_overlap(a, b); };
    const auto same_or_apart = [&](const ggml_tensor * a, const ggml_tensor * b) { return (a->data == b->data && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2]) || apart(a, b); };
    bool ok = apart(m.down, residual) && apart(m.lo, residual) && apart(m.pre, residual) && apart(scratch, residual) && apart(m.pre, m.lo) && apart(scratch, m.lo) && apart(scratch, m.pre) &&
        same_or_apart(m.down, m.lo);
    if (m.post) {
        ok = ok && same_or_apart(old, m.post) && apart(x, m.post) && apart(weights, m.post);
    }
    for (const ggml_tensor * t : { residual, old, x, gamma, (const ggml_tensor *) m.down, (const ggml_tensor *) m.lo, (const ggml_tensor *) m.pre }) {
        ok = ok && (t == nullptr || ggml_cuda_is_aligned(t, 16));
    }
    ok = ok && (uintptr_t) w_up->data % 16 == 0;
    if (!ok) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_WARN("%s: the memory of a mixer does not allow the prompt-mixer kernels\n", __func__);
        }
        return 0;
    }

    const bool round_fast = qwen4_prompt_round_fast();
    const auto stride = [](const ggml_tensor * t, const int dim) { return (int64_t) (t->nb[dim]/sizeof(float)); };

    // mixer-parts: the four streams of 4,096 tokens have 134 MB, more than the L2 cache holds, and two of the jobs read them. So the jobs of a mixer run for
    // 1,024 tokens at a time. Switch it off with ICEPICK_OFF=mixer-parts
    static const bool parts_off = icepick_off("mixer-parts");
    const int64_t n_part  = 1024;
    // The first job reads x and the weights of the old streams, and the memory plan may give their memory to what the later jobs write: as one job after the
    // other that is safe, but not when the later jobs of one part run before the first job of the next part. A value may still take the place of the one of
    // the same token. The weights are few, so they are copied. If something takes the place of x, the mixer runs in one part.
    const auto row_or_apart = [&](const ggml_tensor * a, const ggml_tensor * b) { // rows of b that are read before the same rows of a are written
        if (a == nullptr || b == nullptr) {
            return true;
        }
        const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
        return (a->nb[1] == b->nb[1] && b0 >= a0 && b0 + b->ne[0]*b->nb[0] <= a0 + a->nb[1]) || apart(a, b);
    };
    const bool x_kept = row_or_apart(m.pre, x) && row_or_apart(m.lo, x) && row_or_apart(m.down, x) && apart(scratch, x);
    const bool w_kept = row_or_apart(m.pre, weights) && row_or_apart(m.lo, weights) && row_or_apart(m.down, weights) && apart(scratch, weights);
    const int64_t n_parts = parts_off || !x_kept ? 1 : std::max<int64_t>(1, (n + n_part/2)/n_part);
    if (!parts_off && !x_kept && n >= n_part + n_part/2) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_WARN("icepick: the memory of a mixer does not allow mixer-parts\n");
        }
    }
    const int64_t n_most  = n_parts == 1 ? n : n_part + n_part/2;

    ggml_cuda_pool_alloc<char>  down_rows(ctx->pool(), ggml_cuda_mmq_share_nbytes(n_most, w_down->ne[0]));
    ggml_cuda_pool_alloc<char>  up_rows  (ctx->pool(), ggml_cuda_mmq_share_nbytes(n_most, w_up->ne[0]));
    ggml_cuda_pool_alloc<float> factors  (ctx->pool(), n*QWEN4_P_HC);

    ggml_cuda_pool_alloc<float> weights_copy(ctx->pool());
    const float * weights_d = weights ? (const float *) weights->data : nullptr;
    int64_t       weights_s = weights ? (int64_t) (weights->nb[1]/sizeof(float)) : 0;
    if (n_parts > 1 && !w_kept) {
        weights_copy.alloc(n*QWEN4_P_HC);
        CUDA_CHECK(cudaMemcpy2DAsync(weights_copy.get(), QWEN4_P_HC*sizeof(float), weights->data, weights->nb[1], QWEN4_P_HC*sizeof(float), n, cudaMemcpyDeviceToDevice, ctx->stream()));
        weights_d = weights_copy.get();
        weights_s = QWEN4_P_HC;
    }

    static const bool prefetch = icepick_on("mixer-prefetch"); // off by default: cold mixer lost 0.9 % on the RTX 5090
    // [TAG_CONVERT_SCRATCH] also the rows for the matmuls behind the mixer
    block_q8_1_mmq * rows = ggml_cuda_convert_dst_mmq_d4(*ctx, m.pre, m.pre->ne[0]);
    for (int64_t part = 0; part < n_parts; ++part) {
        const int64_t t0 = part*n_part, np = (part + 1 == n_parts ? n : t0 + n_part) - t0;
        {
            static const bool by_token = !icepick_off("norm-by-token");
            const dim3 grid = by_token ? dim3(std::min<int64_t>(np, ggml_cuda_info().devices[ctx->device].nsm)) : dim3(QWEN4_P_HC, np);
            const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(grid, dim3(QWEN4_P_NORM_THREADS), QWEN4_P_HC*QWEN4_P_NORM_THREADS/WARP_SIZE*sizeof(float), ctx->stream());
            const auto kernel = by_token ? (m.post ? qwen4_prompt_norm<true> : qwen4_prompt_norm<false>) : (m.post ? qwen4_prompt_norm_lane<true> : qwen4_prompt_norm_lane<false>);
            ggml_cuda_kernel_launch(kernel, params,
                    x ? (const float *) x->data + t0*stride(x, 1) : nullptr, (const float *) old->data + t0*stride(old, 2), weights_d ? weights_d + t0*weights_s : nullptr, (const float *) gamma->data,
                    m.post ? (float *) m.post->data + t0*stride(m.post, 2) : nullptr, factors.get() + t0*QWEN4_P_HC, (block_q8_1_mmq *) down_rows.get(), (int) QWEN4_P_EMBD, (int) np,
                    x ? stride(x, 1) : 0, stride(old, 1), stride(old, 2), weights_s, stride(gamma, 1),
                    m.post ? stride(m.post, 1) : 0, m.post ? stride(m.post, 2) : 0,
                    1.0f, m.post ? ggml_get_op_params_f32(m.scale, 0) : 1.0f, ggml_get_op_params_f32(m.norm, 0), round_fast,
                    (const char *) w_down->data, (const char *) w_up->data, prefetch ? (int) ggml_nbytes(w_down) : 0, prefetch ? (int) ggml_nbytes(w_up) : 0);
        }

        ggml_cuda_pool_alloc<float> down_parts(ctx->pool());
        qwen4_prompt_lo_params lo = {};
        static const bool down_off = icepick_off("prompt-down");
        if (down_off || !qwen4_prompt_launch_parts(*ctx, (const char *) w_down->data, w_down->ne[0], w_down->ne[1], w_down->nb[1], (const block_q8_1_mmq *) down_rows.get(), np, down_parts, lo.parts)) {
            ggml_cuda_mul_mat_q8_0_rows(*ctx, w_down, down_rows.get(), np, (float *) m.down->data + t0*stride(m.down, 1), stride(m.down, 1));
            lo.down = (const float *) m.down->data + t0*stride(m.down, 1);
        }
        {
            lo.lo         = (float *) m.lo->data + t0*stride(m.lo, 1);
            lo.rows       = (block_q8_1_mmq *) up_rows.get();
            lo.n_down     = m.down->ne[0];
            lo.n_tokens   = np;
            lo.s_down     = stride(m.down, 1);
            lo.s_lo       = stride(m.lo, 1);
            lo.scale      = ggml_get_op_params_f32(m.lo, 0);
            lo.bias       = ggml_get_op_params_f32(m.lo, 1);
            lo.round_fast = round_fast;

            constexpr int nthreads = 256;
            const int tokens_per_block = nthreads/(QWEN4_P_LO/4);
            const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3((np + tokens_per_block - 1)/tokens_per_block), dim3(nthreads), 0, ctx->stream());
            ggml_cuda_kernel_launch(qwen4_prompt_parts_ahead() ? qwen4_prompt_lo<true> : qwen4_prompt_lo<false>, params, lo);
        }

        {
            const ggml_tensor * root = w_up->view_src ? w_up->view_src : w_up;

            qwen4_prompt_mix_params p = {};
            p.up           = (const char *) w_up->data;
            p.y            = (const block_q8_1_mmq *) up_rows.get();
            p.residual     = (const float *) residual->data + t0*stride(residual, 2);
            p.factors      = factors.get() + t0*QWEN4_P_HC;
            p.gamma        = (const float *) gamma->data;
            p.dst          = (float *) m.pre->data + t0*stride(m.pre, 1);
            p.rows         = rows ? rows + t0 : nullptr;
            p.n_rows       = (int) n;
            p.s_r1         = stride(residual, 1);
            p.s_r2         = stride(residual, 2);
            p.s_gamma      = stride(gamma, 1);
            p.s_dst        = stride(m.pre, 1);
            p.n_tokens     = (int) np;
            p.scale        = ggml_get_op_params_f32(m.pre, 0);
            p.zero         = 0.0f;
            p.round_fast   = round_fast;
            p.up_is_weight = root->buffer && ggml_backend_buffer_get_usage(root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !(root->flags & GGML_TENSOR_FLAG_PARAM);

            // two blocks per SM, all of them at the same time: a block loads its part of the matrix once
            const int nsm     = ggml_cuda_info().devices[ctx->device].nsm;
            const int nvalues = QWEN4_P_EMBD/QWEN4_P_MIX_VALUES;
            const int nparts  = std::max(1, std::min(2*nsm/nvalues, (int) ((np + QWEN4_P_MIX_COLS - 1)/QWEN4_P_MIX_COLS)));
            const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(dim3(nvalues, nparts), dim3(WARP_SIZE, 8), sizeof(qwen4_prompt_mix_shared), ctx->stream());
            ggml_cuda_kernel_launch(qwen4_prompt_mix, params, p);
        }
    }
    if (rows != nullptr) {
        ctx->convert_scratch_set(ggml_cuda_convert_scratch(m.pre), n, ggml_cuda_type_mmq_d4(m.pre->ne[0]));
    }

    qwen4_prompt_log("prompt-mixer", rows != nullptr);
    return n_nodes;
}
