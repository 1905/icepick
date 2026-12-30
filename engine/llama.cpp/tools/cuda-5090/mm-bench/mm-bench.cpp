// Times the kernels of a prompt block of Qwen4-35B-A3B at their real sizes on one RTX 5090.
// It only uses the public ggml API, so one binary runs with the libraries of any build of this fork.
//
//   mm-bench [--only text,text] [--skip text] [--cols 1024] [--samples 5] [--ms 25] [--label text] [--hold MiB]
//
// --hold keeps so much memory of the device from the start, so that everything behind it has another place. Cases that live in the L2 cache are
// some percent faster or slower then, with the same kernels: compare "look back near" only between processes that ran the same cases before it
//
// Each line is a chain of equal jobs with other weights in each job. They are larger than the L2 cache together, so each job
// reads them from video memory, as in the model. The hash covers results: two runs with the same hash computed the same bits.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t N_EXPERT = 256;
static constexpr int64_t N_USED   = 8;

// whether name holds one of the texts of a list with commas
static bool listed(const char * name, const std::string & list) {
    for (size_t p = 0; p <= list.size(); ) {
        const size_t e = std::min(list.find(',', p), list.size());
        if (e > p && strstr(name, list.substr(p, e - p).c_str())) {
            return true;
        }
        p = e + 1;
    }
    return false;
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

enum kind { MAT, EXP_GLU, EXP_DOWN, DELTA, INDEX, LOOK, MIXER, GATES, CHOICE, LAYER };

struct bench_case {
    const char * name;
    kind         what;
    ggml_type    type;
    int64_t      k, rows;
    int          per_block; // jobs in one prompt block of the model
    int          alike = 0; // LOOK: see fill_lists
};

struct options {
    std::string only, skip, label = "-";
    size_t  hold    = 0;
    int64_t cols    = 1024;
    int     samples = 5;
    double  ms      = 25.0;
};

static std::vector<float> noise(size_t n, int seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> base(64*1024 + 61), f(n);
    for (float & v : base) {
        v = dist(rng);
    }
    for (size_t i = 0; i < n; ++i) {
        f[i] = base[(i + 7919*(i/base.size())) % base.size()];
    }
    return f;
}

static void set_floats(ggml_tensor * t, const std::vector<float> & f) {
    ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
}

static void fill_weights(ggml_tensor * t, int seed) {
    const int64_t rows = 61, k = t->ne[0];
    const std::vector<float> f = noise(rows*k, 1000 + seed, 0.05f);
    const size_t row = ggml_row_size(t->type, k), total = ggml_nbytes(t);
    std::vector<uint8_t> slab(row*rows);
    ggml_quantize_chunk(t->type, f.data(), slab.data(), 0, rows, k, nullptr);
    std::vector<uint8_t> buf;
    while (buf.size() < std::min<size_t>(total, 16u << 20)) {
        buf.insert(buf.end(), slab.begin(), slab.end());
    }
    for (size_t off = 0; off < total; off += buf.size()) {
        ggml_backend_tensor_set(t, buf.data(), off, std::min(buf.size(), total - off));
    }
}

// 8 different experts for each token. Some experts are popular, as in a real text
static void fill_ids(ggml_tensor * t, int seed) {
    std::mt19937 rng(seed);
    std::vector<int> order(N_EXPERT);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> w(N_EXPERT);
    for (int i = 0; i < N_EXPERT; ++i) {
        w[order[i]] = 1.0/std::sqrt(8.0 + i);
    }
    std::discrete_distribution<int> dist(w.begin(), w.end());
    std::vector<int32_t> ids(ggml_nelements(t));
    for (size_t i = 0; i < ids.size(); i += N_USED) {
        for (int64_t j = 0; j < N_USED; ++j) {
            do {
                ids[i + j] = dist(rng);
            } while (std::count(ids.begin() + i, ids.begin() + i + j, ids[i + j]) > 0);
        }
    }
    ggml_backend_tensor_set(t, ids.data(), 0, ggml_nbytes(t));
}

// The look back of a prompt block: 8 neighbouring words share a list of old words, each of them picked 320 blocks of 4 old
// words. alike: percent of the picks that all 8 have in common
static void fill_lists(ggml_tensor * rows, ggml_tensor * mask, int64_t n_old, int alike, int seed) {
    std::mt19937 rng(seed);
    const int64_t n_list = rows->ne[0], n_groups = rows->ne[1];
    std::vector<int32_t> r(n_list*n_groups, -1);
    std::vector<ggml_fp16_t> m(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t g = 0; g < n_groups; ++g) {
        std::vector<uint8_t> who(n_old/4, 0);
        const auto pick = [&](uint8_t by, int n) {
            while (n > 0) {
                uint8_t & w = who[rng() % who.size()];
                n -= (w & by) == 0;
                w |= by;
            }
        };
        pick(0xFF, 320*alike/100);
        for (int t = 0; t < 8; ++t) {
            pick(1 << t, 320 - 320*alike/100);
        }
        int64_t n = 0;
        for (size_t p = 0; p < who.size(); ++p) {
            for (int i = 0; who[p] != 0 && i < 4; ++i, ++n) {
                r[g*n_list + n] = 4*p + i;
                for (int t = 0; t < 8; ++t) {
                    if (who[p] >> t & 1) {
                        m[(g*8 + t)*n_list + n] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }
        }
    }
    ggml_backend_tensor_set(rows, r.data(), 0, ggml_nbytes(rows));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
}

static void set_halves(ggml_tensor * t, int seed, float scale) {
    const std::vector<float> f = noise(ggml_nelements(t), seed, scale);
    std::vector<ggml_fp16_t> h(f.size());
    ggml_fp32_to_fp16_row(f.data(), h.data(), f.size());
    ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
}

static uint64_t hash_of(const ggml_tensor * t, uint64_t h) {
    std::vector<uint64_t> d((ggml_nbytes(t) + 7)/8);
    ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
    for (uint64_t v : d) {
        h = (h ^ v)*1099511628211ull;
        h ^= h >> 29;
    }
    return h;
}

// the time of a finished graph and a hash of outs, printed as one line
static void time_sched(ggml_backend_sched_t sched, ggml_cgraph * gf, const bench_case & c, const options & opt, int n_jobs, const std::vector<ggml_tensor *> & outs) {
    for (int i = 0; i < 3; ++i) {
        ggml_backend_sched_graph_compute_async(sched, gf);
    }
    ggml_backend_sched_synchronize(sched);
    double t0 = now_ms();
    ggml_backend_sched_graph_compute_async(sched, gf);
    ggml_backend_sched_synchronize(sched);
    const int reps = std::max(1, (int) (opt.ms/(now_ms() - t0)));
    std::vector<double> us;
    for (int s = 0; s < opt.samples; ++s) {
        t0 = now_ms();
        for (int i = 0; i < reps; ++i) {
            ggml_backend_sched_graph_compute_async(sched, gf);
        }
        ggml_backend_sched_synchronize(sched);
        us.push_back(1000.0*(now_ms() - t0)/reps/n_jobs);
    }
    std::sort(us.begin(), us.end());
    uint64_t h = 14695981039346656037ull;
    for (const ggml_tensor * t : outs) {
        h = hash_of(t, h);
    }
    const double med = us[us.size()/2];
    printf("%-12s %-20s cols %4d  jobs %3d  us/job %8.2f  min %8.2f  max %8.2f  ms/block %6.2f  hash %016llx\n",
        opt.label.c_str(), c.name, (int) opt.cols, n_jobs, med, us.front(), us.back(), med*c.per_block/1000.0, (unsigned long long) h);
    fflush(stdout);
}

// What a prompt block does around each block of the model, at the real sizes: the update of the four lanes, norm, products, gate and
// blend. A stand-in for the block reads c.k MB of other weights in between, so the lanes leave the L2 cache as behind the experts.
// The scheduler allocates the graph, as in the engine, so that the memory plan is measured too.
static void run_mixer(ggml_backend_t backend, const bench_case & c, const options & opt) {
    const int64_t n = opt.cols, E = 2048, HC = 4;
    const int n_jobs = 16;
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead()*(size_t) (4*n_jobs + 8), nullptr, true });
    std::vector<std::vector<ggml_tensor *>> w(n_jobs);
    for (auto & l : w) {
        l = { ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, HC), ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, E*HC, 256 + HC), ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 256, E*HC) };
    }
    ggml_tensor * other = c.k > 0 ? ggml_new_tensor_2d(wctx, GGML_TYPE_F32, E, c.k*(1 << 20)/(E*4)) : nullptr;
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    GGML_ASSERT(wbuf && "not enough GPU memory");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int seed = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t), ++seed) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> f = noise(ggml_nelements(t), 300 + seed, 0.1f);
            for (float & v : f) { v += t == other ? 0.0f : 1.0f; }
            set_floats(t, f);
        } else {
            fill_weights(t, 300 + seed);
        }
    }

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*(size_t) (32*n_jobs + 32) + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_tensor * in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, HC, n);
    ggml_tensor * res = ggml_scale(ctx, in, 0.5f), * cur = nullptr;
    ggml_set_input(in);
    for (const auto & l : w) {
        ggml_tensor * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, res, 1e-6f), l[0]), E*HC, n);
        ggml_tensor * lo = ggml_scale(ctx, ggml_mul_mat(ctx, l[1], xn), 1.0f/HC);
        ggml_tensor * inject = ggml_view_2d(ctx, lo, HC, n, lo->nb[1], 256*sizeof(float));
        ggml_tensor * gate   = ggml_mul_mat(ctx, l[2], ggml_silu(ctx, ggml_view_2d(ctx, lo, 256, n, lo->nb[1], 0)));
        cur = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, E, HC, n), ggml_reshape_3d(ctx, gate, E, HC, n), 1.0f/HC);
        if (other) { // reads all of the other weights, gives one row that changes nothing but the last bits
            cur = ggml_add(ctx, cur, ggml_scale(ctx, ggml_mean(ctx, ggml_reshape_2d(ctx, ggml_sum_rows(ctx, other), other->ne[1], 1)), 1e-3f));
        }
        res = ggml_dsv4_hc_post(ctx, cur, res, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), nullptr);
    }
    ggml_tensor * outs[] = { ggml_scale(ctx, cur, 1.0f), ggml_scale(ctx, res, 1.0f) };
    for (ggml_tensor * t : outs) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    ggml_backend_t        cpu        = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t        backends[] = { backend, cpu };
    ggml_backend_sched_t  sched      = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    ggml_set_output(in); // read again in each run, no node may get its memory
    ggml_backend_sched_set_tensor_backend(sched, in, backend);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf) && "not enough GPU memory");
    set_floats(in, noise(ggml_nelements(in), 299, 1.0f));
    time_sched(sched, gf, c, opt, n_jobs, { outs[0], outs[1] });
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// The output of the running memory (c.k = 1: norm, weight, gate) or of the look back (c.k = 0: gate), and the matmul that reads it
static void run_gates(ggml_backend_t backend, const bench_case & c, const options & opt) {
    const int64_t n = opt.cols, H = c.k ? 32 : 16, D = 4096/H;
    const int n_jobs = 16;
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead()*(size_t) (2*n_jobs + 8), nullptr, true });
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> w(n_jobs);
    for (auto & l : w) {
        l = { ggml_new_tensor_1d(wctx, GGML_TYPE_F32, D), ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 4096, 2048) };
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    GGML_ASSERT(wbuf && "not enough GPU memory");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int i = 0; i < n_jobs; ++i) {
        set_floats(w[i].first, noise(D, 400 + i, 1.0f));
        fill_weights(w[i].second, 400 + i);
    }
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*(size_t) (16*n_jobs + 32) + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_tensor * in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, n), * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*D, H, n);
    std::vector<ggml_tensor *> outs;
    for (const auto & l : w) {
        ggml_tensor * cur = ggml_scale(ctx, in, 0.5f);
        if (c.k) {
            cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), l.first);
        }
        cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, ggml_view_3d(ctx, g, D, H, n, g->nb[1], g->nb[2], D*sizeof(float))));
        cur = ggml_mul_mat(ctx, l.second, ggml_reshape_2d(ctx, cur, 4096, n));
        ggml_build_forward_expand(gf, cur);
        outs.push_back(cur);
    }
    for (ggml_tensor * t : { outs.front(), outs.back() }) {
        ggml_set_output(t);
    }
    ggml_backend_t       cpu        = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t       backends[] = { backend, cpu };
    ggml_backend_sched_t sched      = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    for (ggml_tensor * t : { in, g }) {
        ggml_set_input(t);
        ggml_set_output(t); // read again in each run
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf) && "not enough GPU memory");
    set_floats(in, noise(ggml_nelements(in), 398, 1.0f));
    set_floats(g,  noise(ggml_nelements(g),  399, 1.0f));
    time_sched(sched, gf, c, opt, n_jobs, { outs.front(), outs.back() });
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// The choice of the old blocks for the look back: the 320 best of c.rows blocks for each token, then the list of their old words for
// every 8 tokens and its mask, as qsa_top_k_rows in src/models/qwen4exp.cpp makes them
static void run_choice(ggml_backend_t backend, const bench_case & c, const options & opt) {
    const int64_t n = opt.cols, n_group = 8, n_tail = 3;
    const int n_jobs = 6;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*(size_t) (8*n_jobs + 32) + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_tensor * cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, c.rows), * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, n);
    std::vector<ggml_tensor *> scores, outs;
    for (int i = 0; i < n_jobs; ++i) {
        scores.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.rows, n));
        ggml_tensor * top_k = ggml_top_k(ctx, scores.back(), 320);
        for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_I32 }) {
            ggml_tensor * args[] = { top_k, scores.back(), cells, tail };
            const int64_t groups = (n + n_group - 1)/n_group;
            ggml_tensor * t = ggml_custom_4d(ctx, type, 12288, type == GGML_TYPE_I32 ? groups : groups*n_group, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
            t->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) (4*c.rows);
            t->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_group;
            ggml_build_forward_expand(gf, t);
            outs.push_back(t);
        }
    }
    for (ggml_tensor * t : { outs[0], outs[1], outs[2*n_jobs - 2], outs[2*n_jobs - 1] }) {
        ggml_set_output(t);
    }
    ggml_backend_t       cpu        = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t       backends[] = { backend, cpu };
    ggml_backend_sched_t sched      = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    std::vector<ggml_tensor *> inputs = scores;
    inputs.push_back(cells);
    inputs.push_back(tail);
    for (ggml_tensor * t : inputs) {
        ggml_set_input(t);
        ggml_set_output(t); // read again in each run
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf) && "not enough GPU memory");
    for (int i = 0; i < n_jobs; ++i) { // neighbouring tokens like the same blocks, a part of the scores is 0
        std::vector<float> f = noise(ggml_nelements(scores[i]), 500 + i, 0.3f), common = noise(c.rows*(n/8 + 1), 600 + i, 1.0f);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t p = 0; p < c.rows; ++p) {
                f[t*c.rows + p] = std::max(0.0f, f[t*c.rows + p] + common[t/8*c.rows + p]);
            }
        }
        set_floats(scores[i], f);
    }
    std::vector<int32_t> ids(4*c.rows), last(n_tail*n, -1);
    std::iota(ids.begin(), ids.end(), 0);
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t i = 0; i < t % 4; ++i) {
            last[t*n_tail + i] = (int32_t) i;
        }
    }
    ggml_backend_tensor_set(cells, ids.data(),  0, ggml_nbytes(cells));
    ggml_backend_tensor_set(tail,  last.data(), 0, ggml_nbytes(tail));
    time_sched(sched, gf, c, opt, n_jobs, { outs[0], outs[1], outs[2*n_jobs - 2], outs[2*n_jobs - 1] });
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

// Three small layers at the sizes of the model, so that every job runs behind the job that it has in front in the model: a mixer, the
// matrices around the running memory, a mixer, 8 of 256 experts for each token and the shared expert. A change that makes one job faster
// and the next one slower shows here. Left out: router, running memory, look back.
static void run_layer(ggml_backend_t backend, const bench_case & c, const options & opt) {
    const int64_t n = opt.cols, E = 2048, HC = 4;
    const int n_layers = 3;
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead()*(size_t) (32*n_layers), nullptr, true });
    ggml_context * ctx  = ggml_init({ ggml_tensor_overhead()*(size_t) (160*n_layers) + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    const auto weight = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2 = 1) { return ggml_new_tensor_3d(wctx, type, ne0, ne1, ne2); };
    ggml_tensor * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, HC, n), * res = ggml_scale(ctx, in, 0.5f), * cur = nullptr;
    ggml_tensor * share = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, N_USED, n);
    std::vector<ggml_tensor *> ids;
    const auto mixer = [&](ggml_tensor ** inject) {
        ggml_tensor * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, res, 1e-6f), weight(GGML_TYPE_F32, E, HC)), E*HC, n);
        ggml_tensor * lo = ggml_scale(ctx, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E*HC, 256 + HC), xn), 1.0f/HC);
        *inject = ggml_view_2d(ctx, lo, HC, n, lo->nb[1], 256*sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, 256, E*HC), ggml_silu(ctx, ggml_view_2d(ctx, lo, 256, n, lo->nb[1], 0)));
        ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, E, HC, n), ggml_reshape_3d(ctx, gate, E, HC, n), 1.0f/HC);
        ggml_build_forward_expand(gf, mixed);
        return mixed;
    };
    const auto combine = [&](ggml_tensor * x, ggml_tensor * inject) {
        res = ggml_dsv4_hc_post(ctx, x, res, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), nullptr);
    };
    for (int il = 0; il < n_layers; ++il) {
        ggml_tensor * inject = nullptr;
        cur = mixer(&inject);
        ggml_tensor * qkvz = ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E, 12288), cur);
        ggml_tensor * v = ggml_view_3d(ctx, qkvz, 128, 32, n, 128*sizeof(float), qkvz->nb[1], 0);
        ggml_tensor * z = ggml_view_3d(ctx, qkvz, 128, 32, n, 128*sizeof(float), qkvz->nb[1], 8192*sizeof(float));
        cur = ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, v, 1e-6f), weight(GGML_TYPE_F32, 128, 1)), ggml_sigmoid(ctx, z));
        combine(ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, 4096, E), ggml_reshape_2d(ctx, cur, 4096, n)), inject);

        cur = mixer(&inject);
        ids.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n));
        ggml_tensor * x3 = ggml_reshape_3d(ctx, cur, E, 1, n);
        const ggml_type t_up = il < 2 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K, t_down = il < 2 ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
        ggml_tensor * up   = ggml_mul_mat_id(ctx, weight(t_up, E, 512, N_EXPERT), x3, ids.back());
        ggml_tensor * gate = ggml_mul_mat_id(ctx, weight(t_up, E, 512, N_EXPERT), x3, ids.back());
        ggml_tensor * moe  = ggml_mul(ctx, ggml_mul_mat_id(ctx, weight(t_down, 512, E, N_EXPERT), ggml_swiglu_split(ctx, gate, up), ids.back()), share);
        ggml_tensor * sum  = nullptr;
        for (int64_t i = 0; i < N_USED; ++i) {
            ggml_tensor * one = ggml_view_2d(ctx, moe, E, n, moe->nb[2], i*moe->nb[1]);
            sum = i == 0 ? one : ggml_add(ctx, sum, one);
        }
        ggml_build_forward_expand(gf, sum);
        ggml_tensor * shared = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E, 512), cur), ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E, 512), cur));
        combine(ggml_add(ctx, sum, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, 512, E), shared)), inject);
    }
    ggml_tensor * outs[] = { ggml_scale(ctx, cur, 1.0f), ggml_scale(ctx, res, 1.0f) };
    for (ggml_tensor * t : outs) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    GGML_ASSERT(wbuf && "not enough GPU memory");
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int seed = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t), ++seed) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> f = noise(ggml_nelements(t), 700 + seed, 0.1f);
            for (float & v : f) { v += 1.0f; }
            set_floats(t, f);
        } else {
            fill_weights(t, 700 + seed);
        }
    }
    ggml_backend_t       cpu        = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t       backends[] = { backend, cpu };
    ggml_backend_sched_t sched      = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    std::vector<ggml_tensor *> inputs = ids;
    inputs.push_back(in);
    inputs.push_back(share);
    for (ggml_tensor * t : inputs) {
        ggml_set_input(t);
        ggml_set_output(t); // read again in each run
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf) && "not enough GPU memory");
    set_floats(in, noise(ggml_nelements(in), 699, 1.0f));
    set_floats(share, std::vector<float>(ggml_nelements(share), 0.125f));
    for (size_t i = 0; i < ids.size(); ++i) {
        fill_ids(ids[i], 100 + i);
    }
    time_sched(sched, gf, c, opt, n_layers, { outs[0], outs[1] });
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

static void run_case(ggml_backend_t backend, const bench_case & c, const options & opt) {
    const int64_t n = opt.cols;
    const bool    no_weights = c.what == DELTA || c.what == INDEX || c.what == LOOK;
    if (c.what == MIXER || c.what == GATES || c.what == CHOICE || c.what == LAYER) {
        c.what == LAYER ? run_layer(backend, c, opt) : c.what == MIXER ? run_mixer(backend, c, opt) : c.what == GATES ? run_gates(backend, c, opt) : run_choice(backend, c, opt);
        return;
    }
    const size_t  mat = no_weights ? 0 : ggml_row_size(c.type, c.k)*c.rows;
    const int n_jobs = no_weights ? 6 : c.what != MAT ? 2 : (int) std::min<size_t>(48, std::max<size_t>(5, (130u << 20)/mat));

    ggml_context * wctx = ggml_init({ ggml_tensor_overhead()*(size_t) (2*n_jobs + 8), nullptr, true });
    std::vector<std::vector<ggml_tensor *>> w(n_jobs);
    for (int i = 0; i < n_jobs; ++i) {
        if (c.what == MAT) {
            w[i] = { ggml_new_tensor_2d(wctx, c.type, c.k, c.rows) };
        } else if (!no_weights) { // the matrices of all experts are larger than L2 anyway
            w[i] = i > 0 ? w[0] : std::vector<ggml_tensor *> { ggml_new_tensor_3d(wctx, c.type, c.k, c.rows, N_EXPERT) };
            if (i == 0 && c.what == EXP_GLU) {
                w[0].push_back(ggml_new_tensor_3d(wctx, c.type, c.k, c.rows, N_EXPERT));
            }
        }
    }
    ggml_backend_buffer_t wbuf = nullptr;
    if (!no_weights) {
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        GGML_ASSERT(wbuf && "not enough GPU memory");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        int seed = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
            fill_weights(t, seed++);
        }
    }

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*(size_t) (16*n_jobs + 16) + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outs, ids, masks, old_words;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> lists;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;
    const auto input = [&](std::vector<int64_t> ne, int seed, float scale) {
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, ne.size(), ne.data());
        inputs.push_back({ t, noise(ggml_nelements(t), seed, scale) });
        return t;
    };
    ggml_tensor * x = c.what == MAT ? input({ c.k, n }, 1, 1.0f) : c.what == EXP_GLU ? input({ c.k, 1, n }, 1, 1.0f) : c.what == EXP_DOWN ? input({ c.k, N_USED, n }, 1, 1.0f) : nullptr;
    for (int i = 0; i < n_jobs; ++i) {
        ggml_tensor * out;
        if (c.what == MAT) {
            out = ggml_mul_mat(ctx, w[i][0], x);
        } else if (c.what == DELTA) {
            ggml_tensor * q = input({ 128, 16, n }, 10 + i, 0.09f), * k = input({ 128, 16, n }, 20 + i, 0.09f), * v = input({ 128, 32, n }, 30 + i, 1.0f);
            ggml_tensor * g = input({ 1, 32, n }, 40 + i, 0.02f), * beta = input({ 1, 32, n }, 50 + i, 0.3f), * s = input({ 128, 128, 32 }, 60 + i, 0.2f);
            for (float & f : inputs[inputs.size() - 3].second) { f = -std::fabs(f); }
            for (float & f : inputs[inputs.size() - 2].second) { f = 1.0f/(1.0f + std::exp(-f)); }
            out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, s, nullptr, nullptr, nullptr, nullptr, false);
        } else if (c.what == INDEX) { // scores of c.rows blocks of old words, one weight for all heads
            ggml_tensor * q = input({ c.k, 4, n }, 70 + i, 1.0f), * k = input({ c.k, 1, c.rows }, 80 + i, 1.0f);
            ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.rows, n);
            masks.push_back(m);
            out = ggml_lightning_indexer(ctx, q, k, ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, n), 0.0883883f), m);
        } else if (c.what == LOOK) { // 16 heads, 2 heads of old words, c.rows of them
            const int64_t n_groups = (n + 7)/8;
            ggml_tensor * q  = ggml_permute(ctx, input({ c.k, 16, 8, n_groups }, 70 + i, 1.0f), 0, 2, 1, 3);
            if (i < 2) { // two layers in turn, together they are larger than the L2 cache
                old_words.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.k, 2, c.rows));
                old_words.push_back(ggml_dup_tensor(ctx, old_words.back()));
            }
            ggml_tensor * k0 = old_words[i % 2*2], * v0 = old_words[i % 2*2 + 1];
            ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 12288, 8, 1, n_groups), * r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 12288, n_groups);
            lists.push_back({ r, m });
            out = ggml_flash_attn_ext_rows(ctx, q, ggml_permute(ctx, k0, 0, 2, 1, 3), ggml_permute(ctx, v0, 0, 2, 1, 3), m, r, 1.0f/16.0f, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        } else {
            ids.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n));
            out = ggml_mul_mat_id(ctx, w[i][0], x, ids.back());
            if (c.what == EXP_GLU) {
                out = ggml_swiglu_split(ctx, out, ggml_mul_mat_id(ctx, w[i][1], x, ids.back()));
            }
        }
        ggml_build_forward_expand(gf, out);
        outs.push_back(out);
    }
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(cbuf && "not enough GPU memory");
    for (auto & in : inputs) {
        set_floats(in.first, in.second);
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        fill_ids(ids[i], 100 + i);
    }

    for (size_t i = 0; i < old_words.size(); ++i) {
        set_halves(old_words[i], 90 + i, 1.0f);
    }
    for (size_t i = 0; i < lists.size(); ++i) {
        fill_lists(lists[i].first, lists[i].second, c.rows, c.alike, 200 + i);
    }
    for (ggml_tensor * m : masks) { // the last words do not see the last blocks
        std::vector<ggml_fp16_t> f(ggml_nelements(m), ggml_fp32_to_fp16(0.0f));
        for (int64_t t = 0; t < n; ++t) {
            std::fill(f.begin() + (t + 1)*m->ne[0] - std::min<int64_t>(m->ne[0], (n - t)/4), f.begin() + (t + 1)*m->ne[0], ggml_fp32_to_fp16(-INFINITY));
        }
        ggml_backend_tensor_set(m, f.data(), 0, ggml_nbytes(m));
    }

    for (int i = 0; i < 3; ++i) {
        ggml_backend_graph_compute_async(backend, gf);
    }
    ggml_backend_synchronize(backend);
    double t0 = now_ms();
    ggml_backend_graph_compute_async(backend, gf);
    ggml_backend_synchronize(backend);
    const int reps = std::max(1, (int) (opt.ms/(now_ms() - t0)));
    std::vector<double> us;
    for (int s = 0; s < opt.samples; ++s) {
        t0 = now_ms();
        for (int i = 0; i < reps; ++i) {
            ggml_backend_graph_compute_async(backend, gf);
        }
        ggml_backend_synchronize(backend);
        us.push_back(1000.0*(now_ms() - t0)/reps/n_jobs);
    }
    std::sort(us.begin(), us.end());

    uint64_t h = 14695981039346656037ull;
    h = hash_of(outs.front(), h);
    h = hash_of(outs.back(), h);
    const double med = us[us.size()/2];
    printf("%-12s %-20s cols %4d  jobs %3d  us/job %8.2f  min %8.2f  max %8.2f  ms/block %6.2f  hash %016llx\n",
        opt.label.c_str(), c.name, (int) n, n_jobs, med, us.front(), us.back(), med*c.per_block/1000.0, (unsigned long long) h);
    fflush(stdout);
    ggml_backend_buffer_free(cbuf);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

int main(int argc, char ** argv) {
    options opt;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char * v = argv[i + 1];
        if      (a == "--only")    { opt.only    = v; }
        else if (a == "--skip")    { opt.skip    = v; }
        else if (a == "--hold")    { opt.hold    = std::max(0, atoi(v)); }
        else if (a == "--label")   { opt.label   = v; }
        else if (a == "--cols")    { opt.cols    = std::max(1, atoi(v)); }
        else if (a == "--samples") { opt.samples = std::max(1, atoi(v)); }
        else if (a == "--ms")      { opt.ms      = atof(v); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }

    ggml_backend_load_all_from_path(".");
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        fprintf(stderr, "no GPU found\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);
    ggml_backend_buffer_t held = opt.hold ? ggml_backend_alloc_buffer(backend, opt.hold << 20) : nullptr;
    GGML_ASSERT(!opt.hold || held);

    const bench_case cases[] = { // the jobs per prompt block are counted from the recording of 23 December
        { "q8_0 2048x12288",   MAT,      GGML_TYPE_Q8_0, 2048, 12288, 30 }, // linear_attn_qkvz
        { "q8_0 256x8192",     MAT,      GGML_TYPE_Q8_0,  256,  8192, 80 }, // hc_gate
        { "q8_0 8192x260",     MAT,      GGML_TYPE_Q8_0, 8192,   260, 80 }, // hc_down
        { "q8_0 4096x2048",    MAT,      GGML_TYPE_Q8_0, 4096,  2048, 40 }, // linear_attn_out, attn_output
        { "q8_0 2048x8192",    MAT,      GGML_TYPE_Q8_0, 2048,  8192, 10 }, // Qcur_full
        { "q8_0 2048x512",     MAT,      GGML_TYPE_Q8_0, 2048,   512, 100 }, // ffn_gate, ffn_up, attention k and v
        { "q8_0 512x2048",     MAT,      GGML_TYPE_Q8_0,  512,  2048, 40 }, // ffn_shexp
        { "q8_0 2048x64",      MAT,      GGML_TYPE_Q8_0, 2048,    64, 30 }, // beta_alpha
        { "q4_K gate+up",      EXP_GLU,  GGML_TYPE_Q4_K, 2048,   512, 24 },
        { "q5_K gate+up",      EXP_GLU,  GGML_TYPE_Q5_K, 2048,   512, 16 },
        { "q6_K down",         EXP_DOWN, GGML_TYPE_Q6_K,  512,  2048, 24 },
        { "q5_K down",         EXP_DOWN, GGML_TYPE_Q5_K,  512,  2048, 16 },
        { "gated delta net",   DELTA,    GGML_TYPE_F32,   128,   128, 30 },
        { "look back apart",   LOOK,     GGML_TYPE_F16,   256, 24576, 5 },
        { "look back alike",   LOOK,     GGML_TYPE_F16,   256, 24576, 5, 50 },
        { "look back near",    LOOK,     GGML_TYPE_F16,   256,  6144, 0 }, // lists as long as in "alike", but a quarter of the old words: the L2 cache holds them
        { "layer",             LAYER,    GGML_TYPE_Q8_0,    0,     0, 0 },  // every job behind the one in front of it in the model
        { "mixer",             MIXER,    GGML_TYPE_Q8_0,    0,     0, 0 },  // back to back, the lanes stay in the L2 cache
        { "mixer cold",        MIXER,    GGML_TYPE_Q8_0,  128,     0, 80 }, // with 128 MB of other weights read in between, their time is in here too
        { "memory out",        GATES,    GGML_TYPE_Q8_0,    1,     0, 0 },  // with its matmul, that is why they are not in the sum
        { "look out",          GATES,    GGML_TYPE_Q8_0,    0,     0, 0 },
        { "choice 24k words",  CHOICE,   GGML_TYPE_F32,     0,  6144, 10 }, // of the old blocks, with the list and its mask
        { "index 24k words",   INDEX,    GGML_TYPE_F32,   128,  6144, 10 }, // grows with the text
    };
    const double t0 = now_ms();
    for (const bench_case & c : cases) {
        if ((opt.only.empty() || listed(c.name, opt.only)) && !listed(c.name, opt.skip)) {
            run_case(backend, c, opt);
        }
    }
    printf("# %s: %s, %.1f s\n", opt.label.c_str(), ggml_backend_dev_description(dev), (now_ms() - t0)/1000.0);
    ggml_backend_buffer_free(held);
    ggml_backend_free(backend);
    return 0;
}
