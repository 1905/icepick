// Times the matrix-vector kernels of Qwen4-35B-A3B at their real shapes on one RTX 5090.
// It only uses the public ggml API, so one binary runs with the libraries of any build of this fork.
//
//   mv-bench [--only text] [--cols 1,3] [--samples 5] [--ms 8] [--label text]
//
// --only mixer: the mixers of the model instead, see run_mixers. They are not part of a run without --only.
//
// Each line is a chain of equal jobs, or one round over 8 layers in the order of the model. In front of each matmul runs the
// conversion of its input, as in the model. The weights of a chain are larger than the L2 cache, so each job reads
// them from video memory. The hash covers all results: two runs with the same hash computed the same bits.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr int64_t N_EXPERT = 256;
static constexpr int64_t N_USED   = 8;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct job {
    enum kind { MAT, GLU, EXP_GLU, EXP_DOWN } what; // GLU: the gate and up matrix of the shared expert with SwiGLU
    ggml_type type;
    int64_t   k, rows;
};

struct bench_case {
    const char *     name;
    std::vector<job> jobs;   // one round
    int64_t          rounds; // 0: as many as needed to read 200 MB
};

static size_t weight_bytes(const job & j) { // of the whole tensor(s)
    const size_t mat = ggml_row_size(j.type, j.k)*j.rows;
    return j.what == job::MAT ? mat : j.what == job::GLU ? 2*mat : mat*N_EXPERT*(j.what == job::EXP_GLU ? 2 : 1);
}

static size_t read_bytes(const job & j, int64_t n) { // in one run
    const size_t mat = ggml_row_size(j.type, j.k)*j.rows;
    return j.what == job::MAT ? mat : j.what == job::GLU ? 2*mat : mat*N_USED*n*(j.what == job::EXP_GLU ? 2 : 1);
}

// Rows of random numbers in the format of the weights. They repeat, which does not change what the kernels do.
static const std::vector<uint8_t> & slab(ggml_type type, int64_t k) {
    static std::map<std::pair<int, int64_t>, std::vector<uint8_t>> cache;
    std::vector<uint8_t> & s = cache[{ (int) type, k }];
    if (s.empty()) {
        const int64_t rows = 61;
        std::mt19937 rng(1000*type + k);
        std::normal_distribution<float> dist(0.0f, 0.05f);
        std::vector<float> f(rows*k);
        for (float & v : f) {
            v = dist(rng);
        }
        s.resize(ggml_row_size(type, k)*rows);
        if (type == GGML_TYPE_F32) {
            memcpy(s.data(), f.data(), s.size());
        } else {
            ggml_quantize_chunk(type, f.data(), s.data(), 0, rows, k, nullptr);
        }
    }
    return s;
}

static void fill_weights(ggml_tensor * t, int64_t seed) {
    const std::vector<uint8_t> & s = slab(t->type, t->ne[0]);
    const size_t row    = ggml_row_size(t->type, t->ne[0]);
    const size_t n_slab = s.size()/row;
    const size_t total  = ggml_nbytes(t);
    // a shifted copy of the slab, repeated up to about 16 MB or the size of the tensor, sent in one piece
    std::vector<uint8_t> buf(std::max<size_t>(1, std::min<size_t>(16u << 20, total + s.size() - 1)/s.size())*s.size());
    for (size_t r = 0; r < buf.size()/row; ++r) {
        memcpy(buf.data() + r*row, s.data() + ((r + 7*seed) % n_slab)*row, row);
    }
    for (size_t off = 0; off < total; off += buf.size()) {
        ggml_backend_tensor_set(t, buf.data(), off, std::min(buf.size(), total - off));
    }
}

static uint64_t fnv(uint64_t h, const std::vector<uint8_t> & d) {
    for (uint8_t b : d) {
        h = (h ^ b)*1099511628211ull;
    }
    return h;
}

struct options {
    std::string      only, label = "-";
    std::vector<int> cols = { 1, 3 };
    int              samples = 5;
    double           ms      = 8.0;
};

static void run_case(ggml_backend_t backend, const bench_case & c, const options & opt) {
    int64_t rounds = c.rounds;
    if (rounds == 0) { // experts: one tensor serves many jobs, each with other expert ids
        size_t bytes = 0;
        for (const job & j : c.jobs) {
            bytes += read_bytes(j, 1);
        }
        rounds = std::min<int64_t>(700, std::max<int64_t>(2, (200u << 20)/bytes));
    }
    const bool one_expert_tensor = c.rounds == 0;

    // weights
    ggml_init_params wp = { ggml_tensor_overhead()*(size_t) (2*rounds*c.jobs.size() + 8), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    std::vector<std::vector<ggml_tensor *>> w; // per job
    for (int64_t r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < c.jobs.size(); ++i) {
            const job & j = c.jobs[i];
            if (j.what == job::MAT) {
                const bool twice = weight_bytes(j) > (150u << 20) && r > 0; // the output matrix does not fit into L2 anyway
                w.push_back(twice ? w[i] : std::vector<ggml_tensor *>{ ggml_new_tensor_2d(wctx, j.type, j.k, j.rows) });
            } else if (j.what == job::GLU) {
                w.push_back({ ggml_new_tensor_2d(wctx, j.type, j.k, j.rows), ggml_new_tensor_2d(wctx, j.type, j.k, j.rows) });
            } else if (one_expert_tensor && r > 0) {
                w.push_back(w[i]);
            } else {
                w.push_back({ ggml_new_tensor_3d(wctx, j.type, j.k, j.rows, N_EXPERT) });
                if (j.what == job::EXP_GLU) {
                    w.back().push_back(ggml_new_tensor_3d(wctx, j.type, j.k, j.rows, N_EXPERT));
                }
            }
        }
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) {
        printf("%-12s %-22s not enough GPU memory\n", opt.label.c_str(), c.name);
        ggml_free(wctx);
        return;
    }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int64_t seed = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
        fill_weights(t, seed++);
    }

    for (int n : opt.cols) {
        const size_t n_jobs = w.size();
        ggml_init_params cp = { ggml_tensor_overhead()*(8*n_jobs + 16) + ggml_graph_overhead_custom(8*n_jobs + 16, false), nullptr, true };
        ggml_context * ctx = ggml_init(cp);
        ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, 8*n_jobs + 16, false);
        std::vector<ggml_tensor *> inputs, ids, outs;
        size_t bytes = 0;
        for (size_t i = 0; i < n_jobs; ++i) {
            const job & j = c.jobs[i % c.jobs.size()];
            bytes += read_bytes(j, n);
            ggml_tensor * out = nullptr;
            if (j.what == job::MAT) {
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, j.k, n);
                inputs.push_back(x);
                out = ggml_mul_mat(ctx, w[i][0], x);
            } else if (j.what == job::GLU) {
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, j.k, n);
                inputs.push_back(x);
                out = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w[i][0], x), ggml_mul_mat(ctx, w[i][1], x));
            } else {
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, j.k, j.what == job::EXP_GLU ? 1 : N_USED, n);
                ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n);
                inputs.push_back(x);
                ids.push_back(e);
                out = ggml_mul_mat_id(ctx, w[i][0], x, e);
                if (j.what == job::EXP_GLU) {
                    out = ggml_swiglu_split(ctx, out, ggml_mul_mat_id(ctx, w[i][1], x, e));
                }
            }
            ggml_build_forward_expand(gf, out);
            outs.push_back(out);
        }
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(cbuf && "not enough GPU memory");

        std::mt19937 rng(n);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> noise(16384 + 65536);
        for (float & v : noise) {
            v = dist(rng);
        }
        for (ggml_tensor * x : inputs) {
            std::vector<float> d(ggml_nelements(x));
            for (size_t i = 0, s = rng(); i < d.size(); ++i) {
                d[i] = noise[(s + i) % noise.size()];
            }
            ggml_backend_tensor_set(x, d.data(), 0, ggml_nbytes(x));
        }
        // all experts in random order, then again: no expert is read twice while its rows can still be in the L2 cache
        std::vector<int32_t> pool(N_EXPERT);
        for (int i = 0; i < N_EXPERT; ++i) {
            pool[i] = i;
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        size_t next = 0;
        for (ggml_tensor * e : ids) {
            std::vector<int32_t> d(ggml_nelements(e));
            for (int32_t & id : d) {
                id = pool[next++ % pool.size()];
            }
            ggml_backend_tensor_set(e, d.data(), 0, ggml_nbytes(e));
        }

        // the first two runs launch single kernels, the third captures the CUDA graph
        for (int i = 0; i < 4; ++i) {
            ggml_backend_graph_compute_async(backend, gf);
        }
        ggml_backend_synchronize(backend);
        double t0 = now_ms();
        for (int i = 0; i < 2; ++i) {
            ggml_backend_graph_compute_async(backend, gf);
        }
        ggml_backend_synchronize(backend);
        const int reps = std::max(2, (int) (opt.ms/((now_ms() - t0)/2)));
        std::vector<double> us;
        for (int s = 0; s < opt.samples; ++s) {
            t0 = now_ms();
            for (int i = 0; i < reps; ++i) {
                ggml_backend_graph_compute_async(backend, gf);
            }
            ggml_backend_synchronize(backend);
            us.push_back(1000.0*(now_ms() - t0)/reps);
        }
        std::sort(us.begin(), us.end());

        uint64_t h = 14695981039346656037ull;
        for (ggml_tensor * o : outs) {
            std::vector<uint8_t> d(ggml_nbytes(o));
            ggml_backend_tensor_get(o, d.data(), 0, d.size());
            h = fnv(h, d);
        }
        const double med = us[us.size()/2];
        printf("%-12s %-22s cols %d  jobs %4zu  us/job %8.3f  min %8.3f  max %8.3f  MB/job %7.2f  GB/s %6.0f  hash %016llx\n",
            opt.label.c_str(), c.name, n, n_jobs, med/n_jobs, us.front()/n_jobs, us.back()/n_jobs, bytes/1e6/n_jobs,
            bytes/1e3/med, (unsigned long long) h);
        fflush(stdout);
        ggml_backend_buffer_free(cbuf);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

// Mixers in a row as the engine runs them, with the scheduler that reserves the memory of the joined jobs. Each mixer reads
// a residual of 4 streams and feeds the residual update in front of the next one. with_block: between them the two large
// matmuls of a recurrent layer, so that the weights of the next jobs compete for the memory as in the model.
// The hash covers the last residual, which depends on every job of the chain.
static void run_mixers(ggml_backend_t backend, ggml_backend_t cpu, const char * name, ggml_type type, int n_mixers, bool with_block, const options & opt) {
    constexpr int64_t n_embd = 2048, hc = 4, n_lo = 256;
    ggml_init_params wp = { ggml_tensor_overhead()*(size_t) (5*n_mixers + 8), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    struct weights { ggml_tensor * gamma, * down, * up, * qkvz, * out; };
    std::vector<weights> w(n_mixers);
    for (weights & m : w) {
        m.gamma = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, n_embd, hc);
        m.down  = ggml_new_tensor_2d(wctx, type, n_embd*hc, n_lo + hc);
        m.up    = ggml_new_tensor_2d(wctx, type, n_lo, n_embd*hc);
        m.qkvz  = with_block ? ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, n_embd, 12288) : nullptr;
        m.out   = with_block ? ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 4096, n_embd) : nullptr;
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) {
        printf("%-12s %-22s not enough GPU memory\n", opt.label.c_str(), name);
        ggml_free(wctx);
        return;
    }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int64_t seed  = 0;
    size_t  bytes = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
        fill_weights(t, seed++);
        bytes += ggml_nbytes(t);
    }

    const size_t n_nodes = 32*n_mixers + 16;
    ggml_backend_t backends[] = { backend, cpu };
    for (int n : opt.cols) {
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, n_nodes, false, true);
        ggml_init_params cp = { ggml_tensor_overhead()*n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
        ggml_context * ctx = ggml_init(cp);
        ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, n_nodes, false);

        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n);
        ggml_set_input(x);
        ggml_tensor * res = ggml_scale(ctx, x, 0.5f);
        for (const weights & m : w) {
            // the nodes of build_hc_mix and build_hc_combine in src/models/qwen4exp.cpp
            ggml_tensor * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, res, 1e-6f), m.gamma), n_embd*hc, n);
            ggml_tensor * lo_inject = ggml_scale(ctx, ggml_mul_mat(ctx, m.down, xn), 1.0f/hc);
            ggml_tensor * lo     = ggml_view_2d(ctx, lo_inject, n_lo, n, lo_inject->nb[1], 0);
            ggml_tensor * inject = ggml_view_2d(ctx, lo_inject, hc,   n, lo_inject->nb[1], n_lo*sizeof(float));
            ggml_tensor * gate   = ggml_mul_mat(ctx, m.up, ggml_silu(ctx, lo));
            ggml_tensor * cur    = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, n), ggml_reshape_3d(ctx, gate, n_embd, hc, n), 1.0f/hc);
            ggml_build_forward_expand(gf, cur);
            if (with_block) {
                ggml_tensor * qkvz = ggml_mul_mat(ctx, m.qkvz, cur);
                cur = ggml_mul_mat(ctx, m.out, ggml_silu(ctx, ggml_view_2d(ctx, qkvz, 4096, n, qkvz->nb[1], 0)));
            }
            res = ggml_dsv4_hc_post(ctx, cur, res, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), nullptr);
            ggml_build_forward_expand(gf, res);
        }
        ggml_set_output(res);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            printf("%-12s %-22s cols %d  not enough GPU memory\n", opt.label.c_str(), name, n);
            ggml_backend_sched_free(sched);
            ggml_free(ctx);
            continue;
        }
        std::mt19937 rng(n);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> d(ggml_nelements(x));
        for (float & v : d) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(x, d.data(), 0, ggml_nbytes(x));

        // the first two runs launch single kernels, the third captures the CUDA graph
        for (int i = 0; i < 4; ++i) {
            ggml_backend_sched_graph_compute_async(sched, gf);
        }
        ggml_backend_sched_synchronize(sched);
        double t0 = now_ms();
        for (int i = 0; i < 2; ++i) {
            ggml_backend_sched_graph_compute_async(sched, gf);
        }
        ggml_backend_sched_synchronize(sched);
        const int reps = std::max(2, (int) (opt.ms/((now_ms() - t0)/2)));
        std::vector<double> us;
        for (int s = 0; s < opt.samples; ++s) {
            t0 = now_ms();
            for (int i = 0; i < reps; ++i) {
                ggml_backend_sched_graph_compute_async(sched, gf);
            }
            ggml_backend_sched_synchronize(sched);
            us.push_back(1000.0*(now_ms() - t0)/reps);
        }
        std::sort(us.begin(), us.end());

        std::vector<uint8_t> r(ggml_nbytes(res));
        ggml_backend_tensor_get(res, r.data(), 0, r.size());
        const double med = us[us.size()/2];
        printf("%-12s %-22s cols %d  jobs %4d  us/job %8.3f  min %8.3f  max %8.3f  MB/job %7.2f  GB/s %6.0f  hash %016llx\n",
            opt.label.c_str(), name, n, n_mixers, med/n_mixers, us.front()/n_mixers, us.back()/n_mixers, bytes/1e6/n_mixers,
            bytes/1e3/med, (unsigned long long) fnv(14695981039346656037ull, r));
        fflush(stdout);
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

int main(int argc, char ** argv) {
    options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (v && a == "--only")         { opt.only    = v; }
        else if (v && a == "--label")   { opt.label   = v; }
        else if (v && a == "--samples") { opt.samples = std::max(1, atoi(v)); }
        else if (v && a == "--ms")      { opt.ms      = atof(v); }
        else if (v && a == "--cols") {
            opt.cols.clear();
            std::stringstream ss(v);
            for (std::string s; std::getline(ss, s, ',');) {
                opt.cols.push_back(std::max(1, atoi(s.c_str())));
            }
        } else {
            fprintf(stderr, "usage: %s [--only text] [--cols 1,3] [--samples 5] [--ms 8] [--label text]\n", argv[0]);
            return 1;
        }
        ++i;
    }

    ggml_backend_load_all_from_path(".");
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        fprintf(stderr, "no GPU found\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend);

    const job hc_down  = { job::MAT, GGML_TYPE_Q8_0, 8192,   260 };
    const job hc_up    = { job::MAT, GGML_TYPE_Q8_0,  256,  8192 };
    const job qkvz     = { job::MAT, GGML_TYPE_Q8_0, 2048, 12288 };
    const job ba       = { job::MAT, GGML_TYPE_Q8_0, 2048,    64 };
    const job out4096  = { job::MAT, GGML_TYPE_Q8_0, 4096,  2048 };
    const job attn_q   = { job::MAT, GGML_TYPE_Q8_0, 2048,  8192 };
    const job attn_kv  = { job::MAT, GGML_TYPE_Q8_0, 2048,   512 };
    const job sh_glu   = { job::GLU, GGML_TYPE_Q8_0, 2048,   512 };
    const job sh_down  = { job::MAT, GGML_TYPE_Q8_0,  512,  2048 };
    const job router   = { job::MAT, GGML_TYPE_F32,  2048,   256 };
    const job sh_logit = { job::MAT, GGML_TYPE_F32,  2048,     1 };
    const job blk_key  = { job::MAT, GGML_TYPE_BF16, 2048,   128 };
    const job output   = { job::MAT, GGML_TYPE_Q6_K, 2048, 248320 };
    const job exp4     = { job::EXP_GLU,  GGML_TYPE_Q4_K, 2048,  512 };
    const job exp5     = { job::EXP_GLU,  GGML_TYPE_Q5_K, 2048,  512 };
    const job down5    = { job::EXP_DOWN, GGML_TYPE_Q5_K,  512, 2048 };
    const job down6    = { job::EXP_DOWN, GGML_TYPE_Q6_K,  512, 2048 };
    auto q5 = [](job j) { j.type = GGML_TYPE_Q5_K; return j; };

    // the order of the matmuls in a layer: mixer, attention, mixer, router, experts, shared expert
    const std::vector<job> ffn    = { hc_down, hc_up, router, exp4, down5, sh_logit, sh_glu, sh_down };
    const std::vector<job> linear = { hc_down, hc_up, qkvz, ba, out4096 };
    const std::vector<job> full   = { hc_down, hc_up, blk_key, attn_q, attn_kv, attn_kv, out4096 };
    std::vector<job> layers;
    for (int il = 0; il < 8; ++il) {
        const std::vector<job> & a = il % 4 == 3 ? full : linear;
        layers.insert(layers.end(), a.begin(), a.end());
        layers.insert(layers.end(), ffn.begin(), ffn.end());
    }
    const std::vector<job> drafter = { q5(out4096), q5(hc_down), q5(hc_up), blk_key, q5(attn_q), q5(attn_kv), q5(attn_kv), q5(out4096),
                                       q5(hc_down), q5(hc_up), router, exp5, down5, sh_logit, q5(sh_glu), q5(sh_down), output };

    const std::vector<bench_case> cases = {
        { "8 layers",          layers,       1 },
        { "drafter",           drafter,      1 },
        { "q8_0 8192x260",     { hc_down },  0 },
        { "q8_0 256x8192",     { hc_up },    0 },
        { "q8_0 2048x12288",   { qkvz },     0 },
        { "q8_0 2048x64",      { ba },       0 },
        { "q8_0 4096x2048",    { out4096 },  0 },
        { "q8_0 2048x512",     { attn_kv },  0 },
        { "q8_0 512x2048",     { sh_down },  0 },
        { "q8_0 shared glu",   { sh_glu },   0 },
        { "q5_K shared glu",   { q5(sh_glu) }, 0 },
        { "q5_K 8192x260",     { q5(hc_down) }, 0 },
        { "q6_K 2048x248320",  { output },   0 },
        { "f32 2048x256",      { router },   0 },
        { "bf16 2048x128",     { blk_key },  0 },
        { "q4_K gate+up",      { exp4 },     0 },
        { "q5_K gate+up",      { exp5 },     0 },
        { "q5_K down",         { down5 },    0 },
        { "q6_K down",         { down6 },    0 },
    };
    const double t0 = now_ms();
    for (const bench_case & c : cases) {
        if (opt.only.empty() || strstr(c.name, opt.only.c_str())) {
            run_case(backend, c, opt);
        }
    }
    // more than the L2 cache holds, about as many as in the model
    const struct { const char * name; ggml_type type; int n; bool with_block; } mixers[] = {
        { "mixer q8_0",         GGML_TYPE_Q8_0, 88, false },
        { "mixer q8_0 + block", GGML_TYPE_Q8_0, 24, true  },
        { "mixer q5_K",         GGML_TYPE_Q5_K, 88, false },
    };
    if (!opt.only.empty()) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        for (const auto & m : mixers) {
            if (cpu && strstr(m.name, opt.only.c_str())) {
                run_mixers(backend, cpu, m.name, m.type, m.n, m.with_block, opt);
            }
        }
        ggml_backend_free(cpu);
    }
    printf("# %s: %s, %.1f s\n", opt.label.c_str(), ggml_backend_dev_description(dev), (now_ms() - t0)/1000.0);
    ggml_backend_free(backend);
    return 0;
}
