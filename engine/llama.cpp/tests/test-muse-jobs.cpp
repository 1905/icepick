// The layers of Muse Glimmer 1.5 30B (INT4-Q4_K, or NVFP4 with 4-bit inputs for the feed-forward part) at their real sizes, with random weights: every bit and the time.
//
//   test-muse-jobs [--rows 1,3,8,16,65,1024] [--layers 4] [--kv 8192] [--ms 150] [--label text] [--no-time] [--nvfp4] [--ring 1024] [--one 0] [--save file]
//   test-muse-jobs --check
//
// The graph has the nodes of src/models/muse-glimmer.cpp: layers with the window of 2,048 tokens and, as the last of four, one that sees the whole text, and the output
// matrix behind them. It only uses the public ggml API, so one binary runs with the libraries of any build. For each number of rows it prints a hash of all outputs and of the
// key/value cache, and the time of a layer. ICEPICK_OFF is read once per process: run it twice, with and without a name, and compare the lines. Two equal hashes are the same bits.
// --ring: the new rows start at this cell of the window layers, whose cache is a ring: the cells behind them hold the oldest tokens. Without it they are the last cells.
// The same graph runs several times with other inputs: direct, captured and replayed. Without a GPU it runs on the CPU, which only checks the graph (use --layers 1 --rows 1,8).
// --one: n rows times one matrix of each layer instead of the layers: 0 queries, 1 keys, 2 output of the attention, 3 down matrix of the feed-forward part, 4 its gate and up
// matrix with the SwiGLU, 5 the output matrix (once), 6 queries, keys, values and gate. With few layers they stay in the cache of the card: take 12 for 0, 2 and 6.
// --save: the outputs as raw floats. Exit code 1: NaN in a result, or a graph that cannot be computed.
// --check: every joined job of an RTX 5090 alone. This program runs itself with and without its name in ICEPICK_OFF: the hashes must be the same, and the job must say in the log
// that it was used, only when it is on. The reading kernels that add up in another order (names for ICEPICK_ON) are compared by value: the difference to the normal kernels has
// a limit, two runs give the same bits. Ampere and Ada cards have the jobs for Q4_K. Without such a card there is nothing to check.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "icepick-test-cards.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t N_EMBD = 6656, N_FF = 19968, N_HEAD = 32, N_KV_HEAD = 2, HEAD = 128, N_VOCAB = 202048, WINDOW = 2048, N_SWA = 3072;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t mix(uint64_t h, const void * p, size_t n) {
    const uint64_t * v = (const uint64_t *) p;
    for (size_t i = 0; i < n/8; ++i) {
        h = (h ^ v[i])*0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    return h;
}

// valid Q4_K blocks with random contents. Quantizing real values would take minutes
static void fill_q4_k(ggml_tensor * t, std::mt19937_64 & rng) {
    static std::vector<uint8_t> pool; // blocks of 144 bytes: d, dmin (F16), 12 bytes of scales and mins, 128 bytes of values
    if (pool.empty()) {
        pool.resize(144*400009);
        std::mt19937_64 r(7);
        for (size_t i = 0; i + 8 <= pool.size(); i += 8) {
            const uint64_t v = r();
            memcpy(&pool[i], &v, 8);
        }
        for (size_t b = 0; b < pool.size(); b += 144) {
            const float d = 0.0001f*(1 + r()%8);
            const ggml_fp16_t s[2] = { ggml_fp32_to_fp16(d), ggml_fp32_to_fp16(7.5f*d) };
            memcpy(&pool[b], s, 4);
        }
    }
    std::vector<uint8_t> buf(std::min<size_t>(ggml_nbytes(t), 144*200000));
    for (size_t at = 0; at < ggml_nbytes(t); at += buf.size()) {
        const size_t n = std::min(buf.size(), ggml_nbytes(t) - at), from = 144*(rng() % (pool.size()/144 - buf.size()/144));
        memcpy(buf.data(), pool.data() + from, n);
        ggml_backend_tensor_set(t, buf.data(), at, n);
    }
}

// blocks of 36 bytes: 4 scales of 8 bits, 32 bytes of values. The scales stay away from the codes for NaN
static void fill_nvfp4(ggml_tensor * t, std::mt19937_64 & rng) {
    std::vector<uint8_t> buf(std::min<size_t>(ggml_nbytes(t), 36*800000));
    for (size_t i = 0; i + 4 <= buf.size(); i += 4) {
        const uint32_t v = (uint32_t) (rng() >> 16);
        memcpy(&buf[i], &v, 4);
    }
    for (size_t b = 0; b < buf.size(); b += 36) {
        for (int k = 0; k < 4; ++k) { buf[b + k] = 0x30 + buf[b + k] % 0x20; }
    }
    for (size_t at = 0; at < ggml_nbytes(t); at += buf.size()) {
        ggml_backend_tensor_set(t, buf.data(), at, std::min(buf.size(), ggml_nbytes(t) - at));
    }
}

struct layer {
    ggml_tensor * attn_norm, * q, * k, * v, * gate, * o, * q_norm, * k_norm, * attn_post, * ffn_norm, * ffn_gate, * ffn_up, * ffn_down, * ffn_post;
    ggml_tensor * cache_k, * cache_v;
    bool swa;
};

struct model {
    bool nvfp4 = false;
    bool same_sums = false; // --same-sums: the hint of the engine for batches that check a draft of 9 to 16 rows
    ggml_tensor * scale = nullptr; // one for all matrices, in the file each has its own
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf_w, buf_kv;
    ggml_context_ptr ctx_kv;
    std::vector<layer> layers;
    ggml_tensor * out_norm, * output;
};

static void load(model & m, ggml_backend_t backend, int n_layer, int64_t n_kv_full) {
    const ggml_init_params p = { 64*ggml_tensor_overhead()*(size_t) n_layer, nullptr, true };
    m.ctx.reset(ggml_init(p));
    m.ctx_kv.reset(ggml_init(p));
    auto * c = m.ctx.get();
    auto f = [&](int64_t n) { return ggml_new_tensor_1d(c, GGML_TYPE_F32, n); };
    auto w = [&](int64_t a, int64_t b) { return ggml_new_tensor_2d(c, m.nvfp4 ? GGML_TYPE_NVFP4 : GGML_TYPE_Q4_K, a, b); };
    for (int i = 0; i < n_layer; ++i) {
        layer l;
        l.swa = i % 4 != 3;
        l.attn_norm = f(N_EMBD); l.q = w(N_EMBD, N_HEAD*HEAD); l.k = w(N_EMBD, N_KV_HEAD*HEAD); l.v = w(N_EMBD, N_KV_HEAD*HEAD); l.gate = w(N_EMBD, N_HEAD*HEAD); l.o = w(N_HEAD*HEAD, N_EMBD);
        l.q_norm = f(HEAD); l.k_norm = f(HEAD); l.attn_post = f(N_EMBD); l.ffn_norm = f(N_EMBD);
        l.ffn_gate = w(N_EMBD, N_FF); l.ffn_up = w(N_EMBD, N_FF); l.ffn_down = w(N_FF, N_EMBD); l.ffn_post = f(N_EMBD);
        const int64_t cells = l.swa ? N_SWA : n_kv_full;
        l.cache_k = ggml_new_tensor_2d(m.ctx_kv.get(), GGML_TYPE_F16, N_KV_HEAD*HEAD, cells);
        l.cache_v = ggml_new_tensor_2d(m.ctx_kv.get(), GGML_TYPE_F16, N_KV_HEAD*HEAD, cells);
        m.layers.push_back(l);
    }
    m.scale    = m.nvfp4 ? f(1) : nullptr;
    m.out_norm = f(N_EMBD);
    m.output   = w(N_EMBD, N_VOCAB);
    m.buf_w.reset(ggml_backend_alloc_ctx_tensors(c, backend));
    m.buf_kv.reset(ggml_backend_alloc_ctx_tensors(m.ctx_kv.get(), backend));
    GGML_ASSERT(m.buf_w && m.buf_kv);
    ggml_backend_buffer_set_usage(m.buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937_64 rng(1);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (ggml_tensor * t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> v(ggml_nelements(t));
            for (float & x : v) { x = t == m.scale ? 0.0137f : 1.0f + 0.3f*dist(rng); }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else {
            (m.nvfp4 ? fill_nvfp4 : fill_q4_k)(t, rng);
        }
    }
}

static void reset_cache(const model & m) {
    std::mt19937_64 rng(5);
    std::vector<ggml_fp16_t> v;
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<ggml_fp16_t> pool(65536);
    for (auto & x : pool) { x = ggml_fp32_to_fp16(0.5f*dist(rng)); }
    for (ggml_tensor * t = ggml_get_first_tensor(m.ctx_kv.get()); t; t = ggml_get_next_tensor(m.ctx_kv.get(), t)) {
        v.resize(ggml_nelements(t));
        for (size_t i = 0; i < v.size(); ++i) { v[i] = pool[(i*7 + i/65536*13) & 65535]; }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
}

struct built {
    ggml_context_ptr ctx;
    ggml_cgraph * gf;
    ggml_tensor * x, * pos, * idx_swa, * idx_full, * mask_swa, * mask_full, * res, * logits;
};

static ggml_tensor * norm(ggml_context * c, ggml_tensor * x, ggml_tensor * w, float eps = 1e-5f) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

// as llm_graph_context::build_lora_mm does it. ffn: the file asks for 8-bit inputs for all but the feed-forward matrices
static ggml_tensor * mul(const model & m, ggml_context * c, ggml_tensor * w, ggml_tensor * x, bool ffn = false) {
    ggml_tensor * r = ggml_mul_mat_ext(c, w, x, m.scale, nullptr);
    if (m.nvfp4) {
        ggml_prec_set_acc(r, GGML_PREC_BF16);
        if (!ffn) { ggml_prec_set_src(r, GGML_PREC_Q8, 1); }
    }
    if (m.same_sums) { ggml_mul_mat_set_hint(r, GGML_HINT_SAME_SUMS); }
    return r;
}

// n rows at the end of a text that fills the caches up to their last n cells
static built build(const model & m, int64_t n) {
    built b;
    const ggml_init_params p = { 4096*ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true };
    b.ctx.reset(ggml_init(p));
    ggml_context * c = b.ctx.get();
    b.gf = ggml_new_graph_custom(c, 4096, false);
    auto input = [&](ggml_type t, int64_t a, int64_t d = 1) { ggml_tensor * x = ggml_new_tensor_2d(c, t, a, d); ggml_set_input(x); return x; };
    int64_t kv_full = 0;
    for (const layer & l : m.layers) { kv_full = l.swa ? kv_full : l.cache_k->ne[1]; }
    b.x         = input(GGML_TYPE_F32, N_EMBD, n);
    b.pos       = input(GGML_TYPE_I32, n);
    b.idx_swa   = input(GGML_TYPE_I64, n);
    b.mask_swa  = input(GGML_TYPE_F16, N_SWA, n);
    b.idx_full  = kv_full ? input(GGML_TYPE_I64, n) : nullptr;
    b.mask_full = kv_full ? input(GGML_TYPE_F16, kv_full, n) : nullptr;
    ggml_tensor * inp = ggml_rms_norm(c, b.x, 1e-5f);
    int il = 0;
    for (const layer & l : m.layers) {
        ggml_tensor * res = inp;
        ggml_tensor * cur = norm(c, inp, l.attn_norm);
        ggml_format_name(cur, "attn_norm-%d", il++);
        ggml_tensor * attn_inp = cur;
        ggml_tensor * q = ggml_reshape_3d(c, mul(m, c, l.q, cur), HEAD, N_HEAD, n);
        ggml_tensor * k = ggml_reshape_3d(c, mul(m, c, l.k, cur), HEAD, N_KV_HEAD, n);
        ggml_tensor * v = ggml_reshape_3d(c, mul(m, c, l.v, cur), HEAD, N_KV_HEAD, n);
        q = ggml_rope_ext(c, norm(c, q, l.q_norm), b.pos, nullptr, HEAD, GGML_ROPE_TYPE_NEOX, 1048576, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(c, norm(c, k, l.k_norm), b.pos, nullptr, HEAD, GGML_ROPE_TYPE_NEOX, 1048576, 500000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_build_forward_expand(b.gf, q);
        ggml_build_forward_expand(b.gf, v);
        ggml_tensor * idx = l.swa ? b.idx_swa : b.idx_full;
        ggml_build_forward_expand(b.gf, ggml_set_rows(c, l.cache_k, ggml_view_2d(c, k, N_KV_HEAD*HEAD, n, k->nb[2], 0), idx));
        ggml_build_forward_expand(b.gf, ggml_set_rows(c, l.cache_v, ggml_view_2d(c, v, N_KV_HEAD*HEAD, n, v->nb[2], 0), idx));
        const int64_t cells = l.cache_k->ne[1];
        const size_t  row   = l.cache_k->nb[1];
        ggml_tensor * ck = ggml_view_4d(c, l.cache_k, HEAD, N_KV_HEAD, cells, 1, row/N_KV_HEAD, row, row*cells, 0);
        ggml_tensor * cv = ggml_view_4d(c, l.cache_v, HEAD, N_KV_HEAD, cells, 1, row/N_KV_HEAD, row, row*cells, 0);
        cur = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, ck, 0, 2, 1, 3), ggml_permute(c, cv, 0, 2, 1, 3), l.swa ? b.mask_swa : b.mask_full, 1.0f/sqrtf(float(HEAD)), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(cur, l.swa ? WINDOW : 0);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(c, cur, HEAD*N_HEAD, n);
        ggml_build_forward_expand(b.gf, cur);
        cur = ggml_mul(c, cur, ggml_sigmoid(c, mul(m, c, l.gate, attn_inp)));
        cur = mul(m, c, l.o, cur);
        cur = ggml_mul(c, ggml_rms_norm(c, cur, 1e-8f), l.attn_post);
        ggml_tensor * ffn_inp = ggml_add(c, cur, res);
        cur = norm(c, ffn_inp, l.ffn_norm);
        ggml_tensor * up   = mul(m, c, l.ffn_up, cur, true);
        ggml_tensor * gate = mul(m, c, l.ffn_gate, cur, true);
        cur = mul(m, c, l.ffn_down, ggml_swiglu_split(c, gate, up), true);
        cur = ggml_mul(c, ggml_rms_norm(c, cur, 1e-8f), l.ffn_post);
        inp = ggml_add(c, cur, ffn_inp);
    }
    b.res = inp;
    ggml_set_output(b.res);
    ggml_build_forward_expand(b.gf, b.res);
    // the output matrix sees all rows while drafts are checked, and one row of a prompt block
    ggml_tensor * last = n > 72 ? ggml_view_2d(c, inp, N_EMBD, 1, inp->nb[1], (n - 1)*inp->nb[1]) : inp;
    ggml_tensor * cur = mul(m, c, m.output, norm(c, last, m.out_norm));
    b.logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, ggml_scale(c, cur, 0.196116f), 1.0f/20.0f)), 20.0f);
    ggml_set_output(b.logits);
    ggml_build_forward_expand(b.gf, b.logits);
    return b;
}

// n rows times one matrix of every layer after the other, see --one
static built build_one(const model & m, int64_t n, int which) {
    built b = {};
    const ggml_init_params p = { 4096*ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true };
    b.ctx.reset(ggml_init(p));
    ggml_context * c = b.ctx.get();
    b.gf = ggml_new_graph_custom(c, 4096, false);
    ggml_tensor * w0 = which == 2 ? m.layers[0].o : which == 3 ? m.layers[0].ffn_down : m.layers[0].q;
    b.x = ggml_new_tensor_2d(c, GGML_TYPE_F32, w0->ne[0], n);
    ggml_set_input(b.x);
    const auto add = [&](ggml_tensor * t) {
        b.res = t;
        ggml_set_output(t);
        ggml_build_forward_expand(b.gf, t);
    };
    for (const layer & l : m.layers) {
        if (which == 4) {
            ggml_tensor * up   = mul(m, c, l.ffn_up,   b.x, true);
            ggml_tensor * gate = mul(m, c, l.ffn_gate, b.x, true);
            add(ggml_swiglu_split(c, gate, up));
        } else if (which == 6) {
            for (ggml_tensor * w : { l.q, l.k, l.v, l.gate }) { add(mul(m, c, w, b.x)); }
        } else if (which < 4) {
            add(mul(m, c, which == 0 ? l.q : which == 1 ? l.k : which == 2 ? l.o : l.ffn_down, b.x, which == 3));
        }
    }
    if (which == 5) { add(mul(m, c, m.output, b.x)); }
    b.logits = b.res;
    return b;
}

static void set_inputs(const built & b, int64_t n, unsigned seed, int64_t ring) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(ggml_nelements(b.x));
    for (float & v : x) { v = dist(rng); }
    ggml_backend_tensor_set(b.x, x.data(), 0, ggml_nbytes(b.x));
    const int64_t p0 = 9000;
    if (!b.pos) { return; }
    std::vector<int32_t> pos(n);
    for (int64_t i = 0; i < n; ++i) { pos[i] = p0 + i; }
    ggml_backend_tensor_set(b.pos, pos.data(), 0, ggml_nbytes(b.pos));
    for (int s = 0; s < 2; ++s) {
        ggml_tensor * idx = s ? b.idx_full : b.idx_swa, * mask = s ? b.mask_full : b.mask_swa;
        if (!idx) { continue; }
        const int64_t cells = mask->ne[0];
        std::vector<int64_t> at(n);
        const int64_t start = s || ring < 0 ? cells - n : ring;
        for (int64_t i = 0; i < n; ++i) { at[i] = (start + i) % cells; }
        ggml_backend_tensor_set(idx, at.data(), 0, ggml_nbytes(idx));
        std::vector<ggml_fp16_t> v(cells*n, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n; ++i) {
            // back from its own cell: the rows before it, then the older tokens, but not the cells of the rows behind it
            const int64_t seen = std::min(s ? cells : WINDOW, cells - n + i + 1);
            for (int64_t j = 0; j < seen; ++j) { v[i*cells + (start + i - j + cells) % cells] = 0; }
        }
        ggml_backend_tensor_set(mask, v.data(), 0, ggml_nbytes(mask));
    }
}

#ifndef _WIN32
// the output of this program with other switches and arguments
static std::string run_self(const std::string & self, const std::string & env, const std::string & args) {
    const std::string cmd = env + " '" + self + "' --no-time " + args + " 2>&1";
    std::string res;
    FILE * f = popen(cmd.c_str(), "r");
    GGML_ASSERT(f);
    char buf[4096];
    while (fgets(buf, sizeof(buf), f)) { res += buf; }
    return pclose(f) == 0 ? res : "";
}

static std::string hashes(const std::string & text) {
    std::string res;
    for (size_t at = text.find("hash "); at != std::string::npos; at = text.find("hash ", at + 1)) { res += text.substr(at + 5, 16) + " "; }
    return res;
}

// relative difference of two files of floats: rms of a - b divided by the rms of b, the largest over pieces of 4 MiB. -1: not the same length, nothing in them or NaN
static double difference(const std::string & a, const std::string & b) {
    FILE * f[2] = { fopen(a.c_str(), "rb"), fopen(b.c_str(), "rb") };
    double res = -1;
    std::vector<float> v[2];
    while (f[0] && f[1]) {
        size_t n[2];
        for (int k = 0; k < 2; ++k) {
            v[k].resize(1 << 20);
            n[k] = fread(v[k].data(), sizeof(float), v[k].size(), f[k]);
        }
        if (n[0] != n[1]) { res = -1; break; }
        if (n[0] == 0) { break; }
        double diff = 0, all = 0;
        for (size_t i = 0; i < n[0]; ++i) {
            diff += (double(v[0][i]) - v[1][i])*(double(v[0][i]) - v[1][i]);
            all  += double(v[1][i])*v[1][i];
        }
        if (!(all > 0) || !std::isfinite(diff)) { res = -1; break; }
        res = std::max(res, std::sqrt(diff/all));
    }
    for (FILE * p : f) { if (p) { fclose(p); } }
    return res;
}

// the reading kernels that are off by default and do not give the bits of the normal ones
static int check_values(const std::string & self, const bool only_dp4a) {
    struct gain { const char * name; const char * args; double limit; };
    // q4-flow rounds the inputs as the normal kernel (0.7 % off, measured difference 0.06 %), int8 is about 1.2 % off (measured difference 1.3 %). fp4-flow takes the inputs that the normal kernel rounded, only the order of the sums differs
    // dp4a-t16 multiplies the same rounded numbers as the normal kernels and only adds up in another order
    const gain gains[] = {
        { "dp4a-t16", "--one 4 --rows 2,3,4,8,9,16",     0.0001 },
        { "dp4a-t16", "--one 3 --rows 2,3,4,8,9,16",     0.0001 },
        { "dp4a-t16", "--one 6 --rows 2,3,4,5,8,15,16",  0.0001 },
        { "dp4a-t16", "--one 2 --rows 2,4,7,8,16",       0.0001 },
        { "q4-flow",  "--one 4 --rows 300,1024",         0.003 },
        { "q4-flow",  "--one 3 --rows 256,300,1024",     0.003 },
        { "q4-flow",  "--one 6 --rows 256,300,1024",     0.003 },
        { "q4-int8",  "--one 4 --rows 300,1024",         0.030 },
        { "q4-int8",  "--one 3 --rows 256,300,1024",     0.030 },
        { "q4-int8",  "--one 6 --rows 256,300,1024",     0.030 },
        { "nv-int8",  "--one 6 --rows 256,300,1024 --nvfp4", 0.030 },
        { "nv-int8",  "--one 2 --rows 256,1024 --nvfp4", 0.030 },
        { "fp4-flow", "--one 4 --rows 300,1024 --nvfp4", 0.0001 },
        { "fp4-flow", "--one 3 --rows 300,1024 --nvfp4", 0.0001 },
    };
    const std::string dir = std::filesystem::temp_directory_path().string() + "/test-muse-jobs-" + std::to_string((unsigned long long) now_us());
    std::filesystem::create_directory(dir);
    int n_bad = 0;
    for (const gain & g : gains) {
        if (only_dp4a && strcmp(g.name, "dp4a-t16") != 0) { continue; }
        const std::string args = std::string(g.args) + " --layers 1 --save " + dir;
        const std::string mark = std::string("icepick: ") + g.name + ":";
        const std::string off   = run_self(self, "ICEPICK_ON=none", args + "/off");
        const std::string on    = run_self(self, std::string("ICEPICK_ON=") + g.name, args + "/on");
        const std::string again = run_self(self, std::string("ICEPICK_ON=") + g.name, args + "/on");
        const double diff = difference(dir + "/on", dir + "/off");
        const bool same = !hashes(on).empty() && hashes(on) == hashes(again);
        const bool used = on.find(mark) != std::string::npos && off.find(mark) == std::string::npos;
        const bool ok   = same && used && diff > 0 && diff < g.limit;
        printf("%-14s %-34s difference %.5f %%, limit %.3f %%, twice %s, %s%s\n", g.name, g.args, 100*diff, 100*g.limit, same ? "the same" : "DIFFERENT", used ? "used" : "NOT USED", ok ? "" : "  FAILED");
        fflush(stdout);
        n_bad += !ok;
    }
    std::filesystem::remove_all(dir);
    return n_bad;
}

static int check(const std::string & self, int n_layer) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    const char * desc       = dev ? ggml_backend_dev_description(dev) : "no GPU";
    const bool   ampere_ada = icepick_test_ampere_ada(desc);
    if (!ampere_ada && !strstr(desc, "RTX 5090")) {
        printf("skipped: the joined jobs are for an RTX 5090, Ampere and Ada, this is %s\n", desc);
        return 0;
    }
    printf("%s: %s\n", desc, ampere_ada ? "the jobs for Q4_K" : "all jobs");
    struct gain { const char * name; const char * args; bool q4_k; bool nvfp4; };
    const gain gains[] = {
        { "few-rows",      "--rows 4,8,16,24",              true,  true  },
        { "norm-pair",     "--rows 1,3,8,24,65",            true,  true  },
        { "join-products", "--rows 1,2,3,4,8,16,24",        true,  true  },
        { "few-rows",      "--rows 9,15,16 --same-sums",    true,  true  },
        { "join-products", "--rows 9,15,16 --same-sums",    true,  true  },
        { "look-window",   "--rows 256,1024 --ring 1500",   true,  true  },
        { "nv8-flow",      "--rows 256,300,1024",           false, true  },
        { "copy-rows",     "--rows 25,33,48,64,65,72",      true,  false },
        { "nv8-rows",      "--rows 25,33,48,65,72,73,128",  false, true  },
    };
    const std::string more = " --layers " + std::to_string(n_layer);
    int n_bad = 0;
    for (const gain & g : gains) {
        for (const bool nvfp4 : { false, true }) {
            if (nvfp4 ? !g.nvfp4 || ampere_ada : !g.q4_k) { continue; }
            const std::string args = g.args + more + (nvfp4 ? " --nvfp4" : "");
            const std::string mark = std::string("icepick: ") + g.name + ":";
            const std::string on   = run_self(self, "ICEPICK_OFF=none", args);
            const std::string off  = run_self(self, std::string("ICEPICK_OFF=") + g.name, args);
            const bool same = !hashes(on).empty() && hashes(on) == hashes(off);
            const bool used = on.find(mark) != std::string::npos && off.find(mark) == std::string::npos;
            printf("%-14s %-5s bits %s, %s\n", g.name, nvfp4 ? "NVFP4" : "Q4_K", same ? "the same" : "DIFFERENT", used ? "used" : "NOT USED");
            fflush(stdout);
            n_bad += !same || !used;
        }
    }
    // the kernels for prompt blocks leave the steps while writing alone: every bit, with all their names on
    for (const bool nvfp4 : { false, true }) {
        if (nvfp4 && ampere_ada) { continue; }
        const std::string args = "--rows 1,3,8,16,24,25,65,72,128" + more + (nvfp4 ? " --nvfp4" : "");
        const std::string off  = hashes(run_self(self, "ICEPICK_ON=none", args));
        const bool same = !off.empty() && off == hashes(run_self(self, "ICEPICK_ON=q4-flow,q4-int8,nv-int8,fp4-flow,look-i8", args));
        printf("%-14s %-5s bits %s with all names on\n", "small steps", nvfp4 ? "NVFP4" : "Q4_K", same ? "the same" : "DIFFERENT");
        fflush(stdout);
        n_bad += !same;
    }
    n_bad += check_values(self, ampere_ada);
    printf("%d failed\n", n_bad);
    return n_bad != 0;
}
#endif // _WIN32

int main(int argc, char ** argv) {
    model m;
    std::vector<int64_t> rows = { 1, 3, 5, 8, 16, 24, 65, 1024 };
    int n_layer = 4;
    int64_t n_kv = 8192;
    double ms = 150;
    std::string label = "run";
    bool timed = true;
    bool nvfp4 = false;
    int64_t ring = -1;
    FILE * save = nullptr;
    int one = -1;
    bool checks = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { GGML_ASSERT(i + 1 < argc); return argv[++i]; };
        if (a == "--rows") { rows.clear(); for (const char * s = next(); s; s = strchr(s, ',') ? strchr(s, ',') + 1 : nullptr) { rows.push_back(atoll(s)); } }
        else if (a == "--layers") { n_layer = atoi(next()); }
        else if (a == "--kv") { n_kv = atoll(next()); }
        else if (a == "--ms") { ms = atof(next()); }
        else if (a == "--label") { label = next(); }
        else if (a == "--no-time") { timed = false; }
        else if (a == "--nvfp4") { nvfp4 = true; }
        else if (a == "--same-sums") { m.same_sums = true; }
        else if (a == "--ring") { ring = atoll(next()); }
        else if (a == "--check") { checks = true; }
        else if (a == "--one") { one = atoi(next()); }
        else if (a == "--save") { save = fopen(next(), "wb"); GGML_ASSERT(save); }
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (checks) {
#ifdef _WIN32
        return 0;
#else
        return check(argv[0], n_layer);
#endif
    }
    ggml_backend_load_all();
    ggml_backend_ptr gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    std::vector<ggml_backend_t> backends;
    if (gpu) { backends.push_back(gpu.get()); }
    backends.push_back(cpu.get());
    m.nvfp4 = nvfp4;
    load(m, backends[0], n_layer, n_kv);
    printf("# %s: %s, %s, %d layers, %lld cells\n", label.c_str(), nvfp4 ? "NVFP4" : "Q4_K", ggml_backend_name(backends[0]), n_layer, (long long) n_kv);
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 4096, false, true));
    bool ok = true;
    for (const int64_t n : rows) {
        const built b = one >= 0 ? build_one(m, n, one) : build(m, n);
        ggml_backend_sched_reset(sched.get());
        if (!ggml_backend_sched_alloc_graph(sched.get(), b.gf)) {
            printf("%s rows %lld FAILED to plan\n", label.c_str(), (long long) n);
            return 1;
        }
        uint64_t h = 1;
        bool nan = false;
        for (int run = 0; run < 4; ++run) { // direct, warmup, capture, replay
            reset_cache(m);
            set_inputs(b, n, 100*n + run, ring);
            if (ggml_backend_sched_graph_compute(sched.get(), b.gf) != GGML_STATUS_SUCCESS) {
                printf("%s rows %lld FAILED to run\n", label.c_str(), (long long) n);
                return 1;
            }
            for (const ggml_tensor * t : { b.res, b.logits }) {
                std::vector<float> v(ggml_nelements(t));
                ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
                for (const float f : v) { nan = nan || std::isnan(f); }
                h = mix(h, v.data(), ggml_nbytes(t));
                if (save) { GGML_ASSERT(fwrite(v.data(), sizeof(float), v.size(), save) == v.size()); }
            }
            std::vector<uint8_t> kv;
            for (const layer & l : m.layers) {
                for (const ggml_tensor * t : { l.cache_k, l.cache_v }) {
                    kv.resize(ggml_nbytes(t));
                    ggml_backend_tensor_get(t, kv.data(), 0, kv.size());
                    h = mix(h, kv.data(), kv.size());
                }
            }
        }
        double med = 0, lo = 0;
        if (timed) {
            std::vector<double> t;
            const double end = now_us() + 1000*ms;
            while (t.size() < 9 || (now_us() < end && t.size() < 5000)) {
                const double t0 = now_us();
                ggml_backend_sched_graph_compute(sched.get(), b.gf);
                t.push_back(now_us() - t0);
            }
            std::sort(t.begin(), t.end());
            med = t[t.size()/2];
            lo  = t[t.size()/10];
        }
        printf("%-14s rows %5lld  hash %016llx  graph %9.1f us  (fast tenth %9.1f)%s\n", label.c_str(), (long long) n, (unsigned long long) h, med, lo, nan ? "  NaN: worth nothing" : "");
        fflush(stdout);
        ok = ok && !nan;
    }
    if (save) { fclose(save); }
    return ok ? 0 : 1;
}
