#pragma once

// the small jobs of the qwen4exp layers that the CUDA backend joins, with the sizes and weight types of Qwen4-35B-A3B
// used by test-job-fusion (same bits as the single nodes) and by test-backend-ops (against the CPU)

#include "../ggml/src/ggml-impl.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

struct qwen4exp_builder {
    ggml_context * ctx;   // the nodes and the inputs
    ggml_context * ctx_w; // the weights
    ggml_cgraph  * gf;    // may be NULL for a pattern with one output, whose order of nodes follows from it
    int64_t        n;     // rows (tokens)

    std::vector<ggml_tensor *>                   inputs; // F32 and I32, set before each run
    std::vector<std::pair<ggml_tensor *, int>>   ids;    // of the inputs: distinct ids below the limit in each row
    std::vector<ggml_tensor *>                   outs;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> linked = {}; // I32 ids that begin with the I64 ids of the other input

    ggml_tensor * input(int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, ggml_type type = GGML_TYPE_F32) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        ggml_set_input(t);
        inputs.push_back(t);
        return t;
    }
    ggml_tensor * input_ids(int64_t ne0, int64_t ne1, int limit, ggml_type type = GGML_TYPE_I32) {
        ggml_tensor * t = input(ne0, ne1, 1, type);
        ids.push_back({ t, limit });
        return t;
    }
    ggml_tensor * weight(ggml_type type, int64_t ne0, int64_t ne1 = 1) { return ggml_new_tensor_2d(ctx_w, type, ne0, ne1); }

    ggml_tensor * mm(ggml_type type, ggml_tensor * x, int64_t n_out, const char * size = "") { return ggml_mul_mat(ctx, ggml_set_name(weight(type, x->ne[0], n_out), size), x); }

    // the outputs are copies, so that a pattern keeps the uses that it has in the model
    void out(ggml_tensor * t) {
        t = ggml_scale(ctx, t, 1.0f);
        ggml_set_output(t);
        if (gf) {
            ggml_build_forward_expand(gf, t);
        }
        outs.push_back(t);
    }
};

static constexpr int64_t N_EMBD = 2048;
static constexpr int64_t HC     = 4;

// a hyper-connection mixer: the low-rank gate over the normed streams, their gated mean and the weights of the next residual
static ggml_tensor * hc_mix(qwen4exp_builder & b, ggml_tensor * x, ggml_type type, ggml_tensor ** inject) {
    ggml_context * ctx = b.ctx;
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), b.weight(GGML_TYPE_F32, N_EMBD, HC));
    xn = ggml_reshape_2d(ctx, xn, N_EMBD*HC, b.n);

    ggml_tensor * lo = ggml_scale(ctx, b.mm(type, xn, inject ? 256 + HC : 256), 1.0f/HC);
    if (inject) {
        *inject = ggml_view_2d(ctx, lo, HC, b.n, lo->nb[1], 256*sizeof(float));
        lo      = ggml_view_2d(ctx, lo, 256, b.n, lo->nb[1], 0);
    }
    ggml_tensor * gate = b.mm(type, ggml_silu(ctx, lo), N_EMBD*HC);
    if (inject) {
        return ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, N_EMBD, HC, b.n), ggml_reshape_3d(ctx, gate, N_EMBD, HC, b.n), 1.0f/HC);
    }

    // the output mixer of the main model, with single ops
    ggml_tensor * gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), N_EMBD, HC, b.n);
    ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, N_EMBD, b.n, gated->nb[2], 0));
    for (int64_t s = 1; s < HC; ++s) {
        mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, N_EMBD, b.n, gated->nb[2], s*gated->nb[1]));
    }
    return ggml_scale(ctx, mixed, 1.0f/HC);
}

static void build_hc(qwen4exp_builder & b, ggml_type type) {
    ggml_tensor * x = b.input(N_EMBD, HC, b.n);
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = hc_mix(b, x, type, &inject);
    // several matmuls read the mix, as in front of the attention and of the experts
    ggml_tensor * q = b.mm(type, cur, 512);
    ggml_tensor * k = b.mm(type, cur, 64);
    b.out(q);
    b.out(k);
    ggml_tensor * w = ggml_scale(b.ctx, ggml_sigmoid(b.ctx, inject), 2.0f);
    b.out(ggml_dsv4_hc_post(b.ctx, b.mm(type, cur, N_EMBD), x, w, nullptr));
}

// a layer: two mixers with a block behind each, the residual update of a block and the norm of the next mixer are neighbours
static void build_hc_layer(qwen4exp_builder & b, ggml_type type) {
    ggml_tensor * res = ggml_scale(b.ctx, b.input(N_EMBD, HC, b.n), 0.5f);
    for (int il = 0; il < 3; ++il) {
        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = hc_mix(b, res, type, &inject);
        if (b.gf) {
            ggml_build_forward_expand(b.gf, cur);
        }
        cur = b.mm(type, ggml_silu(b.ctx, b.mm(type, cur, 512, "small")), N_EMBD);
        res = ggml_dsv4_hc_post(b.ctx, cur, res, ggml_scale(b.ctx, ggml_sigmoid(b.ctx, inject), 2.0f), nullptr);
        if (il == 1) {
            b.out(res); // another reader of the residual, like the input of the drafter
        }
    }
    b.out(res);
}

static void build_head(qwen4exp_builder & b, ggml_type type) {
    ggml_tensor * cur = hc_mix(b, b.input(N_EMBD, HC, b.n), type, nullptr);
    b.out(b.mm(GGML_TYPE_Q6_K, cur, 1024));
    b.out(cur);
}

// the output of a gated delta net, the gate is a part of the rows of the merged qkv and gate matmul
static void build_gdn_out(qwen4exp_builder & b) {
    ggml_tensor * x    = b.input(128, 32, b.n);
    ggml_tensor * qkvz = b.input(12288, b.n);
    ggml_tensor * z    = ggml_view_2d(b.ctx, qkvz, 4096, b.n, qkvz->nb[1], 8192*sizeof(float));
    z = ggml_view_3d(b.ctx, z, 128, 32, b.n, 128*sizeof(float), z->nb[1], 0);
    ggml_tensor * cur = ggml_mul(b.ctx, ggml_rms_norm(b.ctx, ggml_scale(b.ctx, x, 0.5f), 1e-6f), b.weight(GGML_TYPE_F32, 128));
    cur = ggml_mul(b.ctx, cur, ggml_sigmoid(b.ctx, z));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_2d(b.ctx, cur, 4096, b.n), N_EMBD));
}

// a gated delta net with the norms, the gate and the sigmoid in front of it, the replay of pending tokens, and the stores of the
// state and of the first tokens, as build_rs_replay in delta-net-base.cpp makes them
static void build_gdn_inputs(qwen4exp_builder & b) {
    const int64_t S = 128, H_k = 16, H = 32, n_pend = 5;
    ggml_context * ctx = b.ctx;
    // nodes and not inputs: every view of an input gets a copy of its own on the device, and a store into an input runs on the
    // CPU. Then the jobs are not neighbours and not joined
    ggml_tensor * conv  = ggml_scale(ctx, b.input((2*H_k + H)*S, b.n), 1.0f);
    ggml_tensor * ba    = ggml_scale(ctx, b.input(2*H, b.n),           1.0f);
    ggml_tensor * cs    = ggml_scale(ctx, b.input(S*S*H, 1),        1.0f);
    ggml_tensor * ck    = ggml_scale(ctx, b.input(S, H_k, n_pend),  1.0f);
    ggml_tensor * cv    = ggml_scale(ctx, b.input(S, H,   n_pend),  1.0f);
    ggml_tensor * cgb   = ggml_scale(ctx, b.input(1, H, 2*n_pend),  1.0f);
    ggml_tensor * pk    = b.input(S, H_k, n_pend);
    ggml_tensor * pv    = b.input(S, H,   n_pend);
    ggml_tensor * pgb   = ggml_scale(ctx, ggml_sigmoid(ctx, b.input(1, H, 2*n_pend)), 0.9f);
    ggml_tensor * n_rep = b.input_ids(1, 1, n_pend);
    ggml_tensor * dt    = b.weight(GGML_TYPE_F32, H);
    ggml_tensor * a     = ggml_scale(ctx, ggml_abs(ctx, b.weight(GGML_TYPE_F32, H)), -0.05f); // the state must not grow

    const size_t row = S*sizeof(float);
    ggml_tensor * q_raw = ggml_view_3d(ctx, conv, S, H_k, b.n, row, conv->nb[1], 0);
    ggml_tensor * k_raw = ggml_view_3d(ctx, conv, S, H_k, b.n, row, conv->nb[1], H_k*row);
    ggml_tensor * v     = ggml_view_3d(ctx, conv, S, H,   b.n, row, conv->nb[1], 2*H_k*row);
    ggml_tensor * beta  = ggml_view_3d(ctx, ba, 1, H, b.n, sizeof(float), ba->nb[1], 0);
    ggml_tensor * alpha = ggml_view_2d(ctx, ba, H, b.n, ba->nb[1], H*sizeof(float));
    ggml_tensor * state = ggml_reshape_3d(ctx, cs, S, S, H);
    ggml_tensor * q     = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, 1e-6f/S), 1.0f/sqrtf((float) S));
    ggml_tensor * k     = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f/S), 1.0f/sqrtf((float) S));
    ggml_tensor * g     = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), a);
    g = ggml_reshape_3d(ctx, g, 1, H, b.n);
    ggml_tensor * s     = ggml_sigmoid(ctx, beta);
    const auto add = [&](ggml_tensor * t) { if (b.gf) { ggml_build_forward_expand(b.gf, t); } };
    for (ggml_tensor * t : { conv, ba, cs, ck, cv, cgb, a, pgb, q_raw, k_raw, v, alpha, beta, state, q, k, g, s }) {
        add(t);
    }

    ggml_tensor * out = ggml_gated_delta_net_ext(ctx, q, k, v, g, s, state, pk, pv, pgb, n_rep, /*keep =*/ b.n <= n_pend);
    const auto store = [&](ggml_tensor * src, ggml_tensor * dst) { add(ggml_cpy(ctx, src, dst)); };
    store(ggml_view_1d(ctx, out, S*S*H, S*H*b.n*sizeof(float)), ggml_view_1d(ctx, cs, S*S*H, 0));
    const int64_t n_st = std::min(b.n, n_pend);
    const auto first = [&](ggml_tensor * x, int64_t t0) { return ggml_view_3d(ctx, x, x->ne[0], x->ne[1], n_st, x->nb[1], x->nb[2], t0*x->nb[2]); };
    store(first(k, 0), first(ck,  0));
    store(first(v, 0), first(cv,  0));
    store(first(g, 0), first(cgb, 0));
    store(first(s, 0), first(cgb, n_pend));
    for (ggml_tensor * t : { cs, ck, cv, cgb }) {
        b.out(t); // not the stores: a store that is an output is not joined
    }
    b.out(ggml_view_2d(ctx, out, S*H, b.n, S*H*sizeof(float), 0));
}

// the gated output of an attention layer, the gate is every other half of a head of the merged q and gate matmul
static void build_attn_out(qwen4exp_builder & b) {
    ggml_tensor * x  = b.input(4096, b.n);
    ggml_tensor * qz = b.input(512, 16, b.n);
    ggml_tensor * z  = ggml_view_3d(b.ctx, qz, 256, 16, b.n, qz->nb[1], qz->nb[2], 256*sizeof(float));
    ggml_tensor * cur = ggml_reshape_3d(b.ctx, ggml_scale(b.ctx, x, 0.5f), 256, 16, b.n);
    cur = ggml_mul(b.ctx, cur, ggml_sigmoid(b.ctx, z));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_2d(b.ctx, cur, 4096, b.n), N_EMBD));
}

// the shared expert with its gate, added to the output of the experts
static void build_shared_expert(qwen4exp_builder & b, ggml_type type) {
    ggml_tensor * x   = b.input(N_EMBD, b.n);
    ggml_tensor * moe = b.input(N_EMBD, b.n);
    // the product of two large values can be too large for the F16 sums of the int8 rows, so these weights are smaller still
    ggml_tensor * cur = ggml_swiglu_split(b.ctx, b.mm(type, x, 512, "smaller"), b.mm(type, x, 512, "smaller"));
    cur = b.mm(type, cur, N_EMBD, "small");
    cur = ggml_mul(b.ctx, cur, ggml_sigmoid(b.ctx, ggml_mul_mat(b.ctx, ggml_set_name(b.weight(GGML_TYPE_F32, N_EMBD), "small"), x)));
    b.out(ggml_add(b.ctx, ggml_scale(b.ctx, moe, 0.5f), cur));
}

// the router: the scores of all experts, the 8 best ones and their weights
static void build_router(qwen4exp_builder & b) {
    ggml_context * ctx = b.ctx;
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur    = hc_mix(b, b.input(N_EMBD, HC, b.n), GGML_TYPE_Q8_0, &inject);
    // small weights, so that more than one expert has a share
    ggml_tensor * logits = ggml_mul_mat(ctx, ggml_set_name(b.weight(GGML_TYPE_F32, N_EMBD, 256), "small"), cur);
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    ggml_tensor * r3     = ggml_reshape_3d(ctx, probs, 1, 256, b.n);
    ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, 8);
    ggml_tensor * weights = ggml_reshape_2d(ctx, ggml_get_rows(ctx, r3, ids), 8, b.n);
    weights = ggml_div(ctx, weights, ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5f, INFINITY));
    weights = ggml_reshape_3d(ctx, weights, 1, 8, b.n);
    if (b.gf) {
        ggml_build_forward_expand(b.gf, weights);
    }
    b.out(weights);
    b.out(ggml_cast(ctx, ids, GGML_TYPE_F32));
    b.out(inject); // the residual update reads it in the model
}

// the end of the expert block: the experts added up by their weights, and the shared expert with its share
static void build_ffn_tail(qwen4exp_builder & b) {
    ggml_context * ctx = b.ctx;
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur     = hc_mix(b, b.input(N_EMBD, HC, b.n), GGML_TYPE_Q8_0, &inject);
    // stand-ins for the results of the expert matmuls and of the router
    ggml_tensor * experts = ggml_scale(ctx, b.input(N_EMBD, 8, b.n), 0.5f);
    ggml_tensor * weights = ggml_reshape_3d(ctx, ggml_soft_max(ctx, b.input(8, b.n)), 1, 8, b.n);
    ggml_tensor * mul     = ggml_mul(ctx, experts, weights);
    ggml_tensor * moe     = ggml_view_2d(ctx, mul, N_EMBD, b.n, mul->nb[2], 0);
    if (b.gf) {
        ggml_build_forward_expand(b.gf, cur);
        ggml_build_forward_expand(b.gf, moe);
    }
    for (int64_t e = 1; e < 8; ++e) {
        moe = ggml_add(ctx, moe, ggml_view_2d(ctx, mul, N_EMBD, b.n, mul->nb[2], e*mul->nb[1]));
        if (b.gf) {
            ggml_build_forward_expand(b.gf, moe);
        }
    }
    ggml_tensor * gate = b.mm(GGML_TYPE_Q8_0, cur, 512, "small");
    ggml_tensor * down = b.mm(GGML_TYPE_Q8_0, ggml_swiglu_split(ctx, gate, b.mm(GGML_TYPE_Q8_0, cur, 512, "small")), N_EMBD, "small");
    // small weights: with large ones the share is 0 or 1 and hides how its product is rounded
    ggml_tensor * share = ggml_set_name(b.weight(GGML_TYPE_F32, N_EMBD), "small");
    down = ggml_mul(ctx, down, ggml_sigmoid(ctx, ggml_mul_mat(ctx, share, cur)));
    b.out(ggml_add(ctx, moe, down));
    b.out(inject); // the residual update reads it in the model
}

// the pooled key of an index block, the mean of its raw keys
static void build_pool(qwen4exp_builder & b) {
    ggml_tensor * rows = ggml_get_rows(b.ctx, ggml_scale(b.ctx, b.input(128, 512), 2.0f), b.input_ids(4*b.n, 1, 512));
    rows = ggml_reshape_3d(b.ctx, rows, 128, 4, b.n);
    ggml_tensor * mean = ggml_cont(b.ctx, ggml_view_2d(b.ctx, rows, 128, b.n, rows->nb[2], 0));
    for (int i = 1; i < 4; ++i) {
        mean = ggml_add(b.ctx, mean, ggml_view_2d(b.ctx, rows, 128, b.n, rows->nb[2], i*rows->nb[1]));
    }
    mean = ggml_scale(b.ctx, mean, 1.0f/4);
    b.out(ggml_mul(b.ctx, ggml_rms_norm(b.ctx, mean, 1e-6f), b.weight(GGML_TYPE_F32, 128)));
}

// the scores of the index blocks with one constant weight, then the cells of the best ones as lists and as mask
static void build_select(qwen4exp_builder & b) {
    const int64_t n_pool = 300, n_top = 64, n_kv = 1200, n_res = n_top*4 + 3 + 5;
    // without weights the scheduler would compute the pattern on the CPU
    ggml_tensor * q      = ggml_mul(b.ctx, b.input(128, 4, b.n), b.weight(GGML_TYPE_F32, 128));
    ggml_build_forward_expand(b.gf, q);
    ggml_tensor * pooled = ggml_reshape_3d(b.ctx, ggml_mul(b.ctx, b.input(128, n_pool), b.weight(GGML_TYPE_F32, 128)), 128, 1, n_pool);
    ggml_tensor * mask   = ggml_cast(b.ctx, ggml_scale(b.ctx, b.input(n_pool, b.n), 0.0f), GGML_TYPE_F16);
    ggml_build_forward_expand(b.gf, mask);
    ggml_tensor * w      = ggml_fill(b.ctx, ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, 4, b.n), 1.0f/sqrtf(128.0f));
    ggml_tensor * score  = ggml_lightning_indexer(b.ctx, q, pooled, w, mask);
    b.out(score);

    // the sentinel n_kv is a missing cell
    ggml_tensor * top_k  = b.input_ids(n_top, b.n, (int) n_pool);
    ggml_tensor * blocks = b.input_ids(4, n_pool, (int) n_kv + 1);
    ggml_tensor * extra  = b.input_ids(3, b.n, (int) n_kv + 1);
    const auto select = [&](ggml_type type) {
        ggml_tensor * args[] = { top_k, score, blocks, extra };
        ggml_tensor * res = ggml_custom_4d(b.ctx, type, n_res, b.n, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t params[2] = { (int32_t) n_kv, 1 };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        return res;
    };
    ggml_tensor * sel  = select(GGML_TYPE_F16);
    ggml_tensor * rows = select(GGML_TYPE_I32);
    for (ggml_tensor * t : { ggml_reshape_2d(b.ctx, sel, n_res, b.n), rows }) {
        ggml_set_output(t);
        ggml_build_forward_expand(b.gf, t);
        b.outs.push_back(t);
    }
}

// the whole selection: the pooled keys from the cache, the scores of n_pool blocks, the best 128 and the lists of their cells
static void build_index(qwen4exp_builder & b, const int64_t n_pool, const int64_t n_max = 128) {
    ggml_context * ctx = b.ctx;
    const int64_t n_top = std::min(n_pool, n_max), n_kv = 4*n_pool, n_res = 6*n_max;
    // the weights only make the scheduler compute the pattern on the GPU
    ggml_tensor * cache = ggml_cast(ctx, ggml_mul(ctx, b.input(256, n_pool), ggml_set_name(b.weight(GGML_TYPE_F32, 256), "small")), GGML_TYPE_F16);
    ggml_build_forward_expand(b.gf, cache);
    // -inf for the blocks that a row does not see: the values are not above 0 there. Zeros give many equal scores.
    ggml_tensor * mask = ggml_mul(ctx, b.input(n_pool, b.n), b.weight(GGML_TYPE_F32, n_pool));
    mask = ggml_cast(ctx, ggml_log(ctx, ggml_step(ctx, mask)), GGML_TYPE_F16);
    ggml_build_forward_expand(b.gf, mask);
    ggml_tensor * cells  = b.input_ids(n_pool, 1, (int) n_pool);
    ggml_tensor * blocks = b.input_ids(4, n_pool, (int) n_kv + 1);
    ggml_tensor * extra  = b.input_ids(3, b.n, (int) n_kv + 1);
    ggml_tensor * q      = ggml_mul(ctx, b.input(128, 4, b.n), b.weight(GGML_TYPE_F32, 128));
    ggml_build_forward_expand(b.gf, q);

    ggml_tensor * pooled = ggml_get_rows(ctx, ggml_view_2d(ctx, cache, 128, n_pool, cache->nb[1], 128*sizeof(ggml_fp16_t)), cells);
    pooled = ggml_reshape_3d(ctx, pooled, 128, 1, n_pool);
    ggml_build_forward_expand(b.gf, pooled);
    ggml_tensor * w     = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, b.n), 1.0f/sqrtf(128.0f));
    ggml_tensor * score = ggml_lightning_indexer(ctx, q, pooled, w, mask);
    ggml_tensor * top_k = ggml_top_k(ctx, score, (int) n_top);
    for (const ggml_type type : { GGML_TYPE_I32, GGML_TYPE_F16 }) {
        ggml_tensor * args[] = { top_k, score, blocks, extra };
        ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, b.n, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t params[2] = { (int32_t) n_kv, 1 };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
        ggml_set_output(res);
        ggml_build_forward_expand(b.gf, res);
        b.outs.push_back(res);
    }
}

// the start of a look-back layer: index keys, queries, keys and values with their norms, rotations and stores, then the
// scores of the old blocks. The nodes are in the order of the model.
static void build_look(qwen4exp_builder & b) {
    ggml_context * ctx = b.ctx;
    const int64_t n = b.n, n_cells = 2048, n_pool = 64, n_new = n/4 + 1; // as the model pads it
    int sections[GGML_MROPE_SECTIONS] = { 11, 11, 10, 0 };
    const auto rope = [&](ggml_tensor * x, ggml_tensor * pos) {
        return ggml_rope_multi(ctx, x, pos, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    const auto norm = [&](ggml_tensor * x) { return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), b.weight(GGML_TYPE_F32, x->ne[0])); };
    const auto cache = [&](int64_t n_row) {
        ggml_tensor * c = ggml_cast(ctx, ggml_mul(ctx, b.input(n_row, n_cells), ggml_set_name(b.weight(GGML_TYPE_F32, n_row), "small")), GGML_TYPE_F16);
        ggml_build_forward_expand(b.gf, c);
        return c;
    };
    ggml_tensor * cache_i = cache(256);
    ggml_tensor * cache_k = cache(512);
    ggml_tensor * cache_v = cache(512);
    ggml_tensor * keys    = ggml_view_2d(ctx, cache_i, 128, n_cells, cache_i->nb[1], 0);
    ggml_tensor * pooled  = ggml_view_2d(ctx, cache_i, 128, n_cells, cache_i->nb[1], 128*sizeof(ggml_fp16_t));
    ggml_tensor * mask    = ggml_cast(ctx, ggml_mul(ctx, b.input(n_pool, n), ggml_set_name(b.weight(GGML_TYPE_F32, n_pool), "small")), GGML_TYPE_F16);
    ggml_build_forward_expand(b.gf, mask);

    ggml_tensor * inject  = nullptr;
    ggml_tensor * cur     = hc_mix(b, b.input(N_EMBD, HC, n), GGML_TYPE_Q8_0, &inject);
    ggml_build_forward_expand(b.gf, cur);
    ggml_tensor * pos     = b.input_ids(4*n, 1, 262144/4);
    ggml_tensor * new_pos = b.input_ids(4*n_new, 1, 262144/4);
    ggml_tensor * cells   = b.input_ids(n, 1, (int) n_cells, GGML_TYPE_I64);

    // the raw keys, then the mean of 4 of them as the key of a new block
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, keys, b.mm(GGML_TYPE_BF16, cur, 128), cells));
    ggml_tensor * members = b.input_ids(4*n_new, 1, (int) n_cells);
    b.linked.push_back({ members, cells }); // a new block holds the tokens of this graph
    ggml_tensor * rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, keys, members), 128, 4, n_new);
    ggml_tensor * mean = ggml_cont(ctx, ggml_view_2d(ctx, rows, 128, n_new, rows->nb[2], 0));
    for (int i = 1; i < 4; ++i) {
        mean = ggml_add(ctx, mean, ggml_view_2d(ctx, rows, 128, n_new, rows->nb[2], i*rows->nb[1]));
    }
    mean = rope(ggml_reshape_3d(ctx, norm(ggml_scale(ctx, mean, 0.25f)), 128, 1, n_new), new_pos);
    ggml_build_forward_expand(b.gf, pooled);
    mean = ggml_view_2d(ctx, mean, 128, n_new, mean->nb[2], 0);
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, pooled, mean, b.input_ids(n_new, 1, (int) n_cells, GGML_TYPE_I64)));

    ggml_tensor * qg = b.mm(GGML_TYPE_Q8_0, cur, 8192);
    ggml_tensor * q  = rope(norm(ggml_view_3d(ctx, qg, 256, 16, n, 512*sizeof(float), qg->nb[1], 0)), pos);
    q = ggml_pad(ctx, q, 0, 0, 0, 0);
    ggml_build_forward_expand(b.gf, q);
    ggml_tensor * v = ggml_reshape_3d(ctx, b.mm(GGML_TYPE_Q8_0, cur, 512), 256, 2, n);
    ggml_build_forward_expand(b.gf, v);
    ggml_tensor * k = rope(norm(ggml_reshape_3d(ctx, b.mm(GGML_TYPE_Q8_0, cur, 512), 256, 2, n)), pos);
    ggml_build_forward_expand(b.gf, k);
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, cache_k, ggml_reshape_2d(ctx, k, 512, n), cells));
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, cache_v, ggml_reshape_2d(ctx, v, 512, n), cells));

    ggml_tensor * iq = rope(norm(ggml_reshape_3d(ctx, b.mm(GGML_TYPE_BF16, cur, 512), 128, 4, n)), pos);
    ggml_build_forward_expand(b.gf, iq);
    ggml_tensor * old = ggml_reshape_3d(ctx, ggml_get_rows(ctx, pooled, b.input_ids(n_pool, 1, (int) n_cells)), 128, 1, n_pool);
    ggml_tensor * w   = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n), 1.0f/sqrtf(128.0f));
    b.out(ggml_lightning_indexer(ctx, iq, old, w, mask));
    b.out(q);
    b.out(ggml_view_3d(ctx, qg, 256, 16, n, 512*sizeof(float), qg->nb[1], 256*sizeof(float)));
    for (ggml_tensor * c : { cache_i, cache_k, cache_v }) {
        b.out(ggml_cast(ctx, c, GGML_TYPE_F32));
    }
    b.out(inject); // the residual update reads it in the model
}

// the raw key goes into the first half of a cache row, the pooled key of an earlier step stays in the second half
static void build_key_store(qwen4exp_builder & b) {
    const int64_t n_cells = std::max<int64_t>(512, b.n); // each row has a cell of its own, else the last writer wins
    ggml_tensor * cache = ggml_scale(b.ctx, b.input(256, n_cells), 1.0f);
    ggml_tensor * keys  = ggml_view_2d(b.ctx, cache, 128, n_cells, cache->nb[1], 0);
    ggml_tensor * k     = b.mm(GGML_TYPE_BF16, b.input(N_EMBD, b.n), 128);
    ggml_build_forward_expand(b.gf, ggml_set_rows(b.ctx, keys, k, b.input_ids(b.n, 1, (int) n_cells, GGML_TYPE_I64)));
    b.out(cache);
}

// the start of a recurrent layer with rollback by replay: copies of the pending rows, the convolution of q, k and v with
// its history, which it also updates, and the matmul of beta and alpha
static void build_memory_in(qwen4exp_builder & b) {
    ggml_context * ctx = b.ctx;
    const int64_t C = 8192, n_conv = 3, n_hist = n_conv + 5;
    ggml_tensor * hist = ggml_scale(ctx, b.input(C, n_hist), 1.0f);
    ggml_build_forward_expand(b.gf, hist);
    ggml_tensor * cell = b.input_ids(1, 1, 2);
    ggml_tensor * cols = b.input_ids(n_conv, 1, 5);
    ggml_tensor * tables[3];
    ggml_tensor * rows[3];
    const int64_t n_row[3] = { 10240, 20480, 320 };
    for (int i = 0; i < 3; ++i) {
        tables[i] = ggml_scale(ctx, b.input(n_row[i], 2), 2.0f);
        ggml_build_forward_expand(b.gf, tables[i]);
    }
    // the residual is mixed in front of the layer, as q8_1 rows for both matmuls
    ggml_tensor * inject = nullptr;
    ggml_tensor * cur  = hc_mix(b, b.input(N_EMBD, HC, b.n), GGML_TYPE_Q8_0, &inject);
    ggml_tensor * qkvz = b.mm(GGML_TYPE_Q8_0, cur, 12288);
    ggml_build_forward_expand(b.gf, qkvz);
    for (int i = 0; i < 3; ++i) {
        rows[i] = ggml_get_rows(ctx, tables[i], cell);
        ggml_build_forward_expand(b.gf, rows[i]);
    }

    ggml_tensor * hist3 = ggml_reshape_3d(ctx, hist, C, n_hist, 1);
    ggml_tensor * x     = ggml_view_3d(ctx, qkvz, C, b.n, 1, qkvz->nb[1], qkvz->nb[1]*b.n, 0);
    ggml_tensor * cat   = ggml_concat(ctx, ggml_get_rows(ctx, hist3, cols), x, 1);
    ggml_tensor * conv  = ggml_cont(ctx, ggml_transpose(ctx, cat));
    const int64_t n_dst = b.n <= 5 ? n_conv + b.n : n_conv;
    ggml_tensor * tail  = ggml_view_3d(ctx, cat, C, n_dst, 1, cat->nb[1], cat->nb[2], (n_conv + b.n - n_dst)*cat->nb[1]);
    ggml_tensor * dst   = ggml_view_3d(ctx, ggml_reshape_3d(ctx, hist, C, n_hist, 1), C, n_dst, 1, hist->nb[1], hist->nb[1]*n_hist, 0);
    ggml_tensor * store = ggml_cpy(ctx, tail, dst);
    ggml_build_forward_expand(b.gf, store);
    ggml_tensor * silu  = ggml_silu(ctx, ggml_ssm_conv(ctx, conv, b.weight(GGML_TYPE_F32, n_conv + 1, C)));
    ggml_build_forward_expand(b.gf, silu);
    ggml_tensor * ba    = b.mm(GGML_TYPE_Q8_0, cur, 64);
    ggml_build_forward_expand(b.gf, ba);

    b.out(ggml_reshape_2d(ctx, silu, C, b.n));
    b.out(ba);
    for (ggml_tensor * t : rows) {
        b.out(t);
    }
    // the cache outlives the layer
    b.out(hist);
    for (ggml_tensor * t : tables) {
        b.out(t);
    }
    b.out(ggml_view_2d(ctx, qkvz, 4096, b.n, qkvz->nb[1], C*sizeof(float)));
    b.out(inject); // the residual update reads it in the model
}

// a tensor that changes between two matmuls that read it: the second one must see the new values
static void build_stale(qwen4exp_builder & b) {
    ggml_tensor * x = ggml_scale(b.ctx, b.input(N_EMBD, b.n), 2.0f);
    ggml_tensor * y = b.input(N_EMBD, b.n);
    b.out(b.mm(GGML_TYPE_Q8_0, x, 256));
    b.out(b.mm(GGML_TYPE_Q8_0, x, 64));
    ggml_tensor * x2 = ggml_add_inplace(b.ctx, x, y);
    ggml_build_forward_expand(b.gf, x2);
    b.out(b.mm(GGML_TYPE_Q8_0, x, 256));                                    // through the tensor
    b.out(b.mm(GGML_TYPE_Q8_0, x2, 256));                                   // through the result of the write
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_3d(b.ctx, x2, N_EMBD, b.n, 1), 64)); // through a view of it
    ggml_tensor * x3 = ggml_scale_inplace(b.ctx, ggml_view_2d(b.ctx, x, 256, b.n, x->nb[1], 512*sizeof(float)), 3.0f);
    ggml_build_forward_expand(b.gf, x3);
    b.out(b.mm(GGML_TYPE_Q8_0, x2, 64));                                    // after a write to a part of it
}

// readers with other row lengths, with and without padding of the converted rows
static void build_reshape(qwen4exp_builder & b) {
    ggml_tensor * x = ggml_scale(b.ctx, b.input(512, b.n), 2.0f);
    b.out(b.mm(GGML_TYPE_Q8_0, x, 256));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_2d(b.ctx, x, 256, 2*b.n), 256));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_2d(b.ctx, x, 128, 4*b.n), 256));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_1d(b.ctx, x, 512*b.n), 64));
    ggml_tensor * p = ggml_scale(b.ctx, b.input(96, 2*b.n), 2.0f);
    b.out(b.mm(GGML_TYPE_Q8_0, p, 256));
    b.out(b.mm(GGML_TYPE_Q8_0, p, 64));
    b.out(b.mm(GGML_TYPE_Q8_0, ggml_reshape_2d(b.ctx, p, 192, b.n), 64));
}

struct qwen4exp_pattern {
    const char * name;
    std::function<void(qwen4exp_builder &)> build;
    // The engine has never computed these with single nodes: topk_moe_cuda, moe_weighted_reduction and rms_norm_mul_rope join
    // them with their own order of the roundings. The kernels of qwen4-tail.cu copy those, not the single nodes.
    bool joined_before = false;
};

static const std::vector<qwen4exp_pattern> qwen4exp_patterns = {
    { "hc_q8_0",            [](qwen4exp_builder & b) { build_hc(b, GGML_TYPE_Q8_0); } },
    { "hc_q5_k",            [](qwen4exp_builder & b) { build_hc(b, GGML_TYPE_Q5_K); } },
    { "layer_q8_0",         [](qwen4exp_builder & b) { build_hc_layer(b, GGML_TYPE_Q8_0); } },
    { "layer_q5_k",         [](qwen4exp_builder & b) { build_hc_layer(b, GGML_TYPE_Q5_K); } },
    { "head_q8_0",          [](qwen4exp_builder & b) { build_head(b, GGML_TYPE_Q8_0); } },
    { "gdn_out",            build_gdn_out },
    { "gdn_inputs",         build_gdn_inputs },
    { "attn_out",           build_attn_out },
    { "shared_expert_q8_0", [](qwen4exp_builder & b) { build_shared_expert(b, GGML_TYPE_Q8_0); } },
    { "shared_expert_q5_k", [](qwen4exp_builder & b) { build_shared_expert(b, GGML_TYPE_Q5_K); } },
    { "router",             build_router,   true },
    { "ffn_tail",           build_ffn_tail, true },
    { "pool",               build_pool },
    { "select",             build_select },
    { "index_64",           [](qwen4exp_builder & b) { build_index(b, 64); } },
    { "index_320",          [](qwen4exp_builder & b) { build_index(b, 320); } },
    { "index_6144",         [](qwen4exp_builder & b) { build_index(b, 6144); } },
    // Qwen4 looks back at the best 512 blocks of 4 cells
    { "index_320_of_512",   [](qwen4exp_builder & b) { build_index(b, 320, 512); } },
    { "index_512_of_512",   [](qwen4exp_builder & b) { build_index(b, 512, 512); } },
    { "index_768_of_512",   [](qwen4exp_builder & b) { build_index(b, 768, 512); } },
    { "index_6144_of_512",  [](qwen4exp_builder & b) { build_index(b, 6144, 512); } },
    { "index_16384_of_512", [](qwen4exp_builder & b) { build_index(b, 16384, 512); } },
    { "look",               build_look,     true },
    { "key_store",          build_key_store },
    { "memory_in",          build_memory_in },
    { "stale",              build_stale },
    { "reshape",            build_reshape },
};
