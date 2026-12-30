// Kernels for blocks of 2,048 and more tokens of Qwen4-35B-A3B that round in another way than the ones before, or that cut a block into parts.
//
//   experts  products of the experts against exact arithmetic (weights of the file times float inputs). The 8 bit kernels are 1.2 to 1.6 % away because they
//            round the inputs, experts-half less than 0.1 %. Fails without it. With ICEPICK_ON=experts-i8 the limit is 4 %
//   delta    the memory block against the CPU. With ICEPICK_ON=gdn-half also whether that one ran
//   mixer    small layers with the memory plan of the scheduler: the jobs of a mixer in parts (mixer-parts) against the same in one go. The plan may give the
//            memory of an input to an output. In one go that is safe, in parts it once was not, and the model computed NaN. The layers have experts too: the
//            weighted sum of their results in the down product (experts-sum) against the sum in a job of its own, and the same bits in every run
//
// The switches are read once per process, so the program starts itself again for the other side of a comparison.
// Without a GPU of compute capability 12.0 there is nothing to test.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-icepick.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::string g_log;
static void on_log(ggml_log_level, const char * text, void *) { g_log += text; }
static bool used(const char * name) { return g_log.find(std::string("use the ") + name + " kernel") != std::string::npos; }

static std::vector<float> noise(size_t n, int seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> f(n);
    for (float & v : f) { v = dist(rng); }
    return f;
}

static std::vector<float> floats(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> f(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) { memcpy(f.data(), raw.data(), raw.size()); } else { ggml_get_type_traits(t->type)->to_float(raw.data(), f.data(), f.size()); }
    return f;
}

static void set_weights(ggml_tensor * t, int seed) {
    const std::vector<float> f = noise(ggml_nelements(t), seed, 0.05f);
    std::vector<uint8_t> q(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, f.data(), q.data(), 0, ggml_nelements(t)/t->ne[0], t->ne[0], nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

static double silu(double x) { return x/(1.0 + std::exp(-x)); }

static bool experts(ggml_backend_t gpu, ggml_type type, bool glu, int64_t k, int64_t rows, int64_t n, double limit) {
    const int64_t n_expert = 12, n_used = 8;
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * up = ggml_new_tensor_3d(ctx, type, k, rows, n_expert), * gate = ggml_new_tensor_3d(ctx, type, k, rows, n_expert);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, glu ? 1 : n_used, n), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
    ggml_tensor * out = ggml_mul_mat_id(ctx, up, x, ids);
    if (glu) { out = ggml_swiglu_split(ctx, ggml_mul_mat_id(ctx, gate, x, ids), out); }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) { printf("not enough GPU memory\n"); return false; }
    set_weights(up, 1);
    set_weights(gate, 2);
    std::vector<float> xf = noise(ggml_nelements(x), 3, 1.0f);
    for (int64_t t = 0; t < ggml_nelements(x)/k; ++t) { xf[t*k + (t*37) % k] *= 60.0f; } // each row has one large value, as the states of the model
    for (int64_t i = 0; i < k; ++i) { xf[5*k + i] = 0.0f; }                                // and one row is empty
    ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
    std::mt19937 rng(4);
    std::vector<int32_t> id(n_used*n);
    for (int64_t t = 0; t < n; ++t) { // expert 0 gets every token, expert 11 none
        std::vector<int32_t> e = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        std::shuffle(e.begin(), e.end(), rng);
        e.insert(e.begin() + rng() % n_used, 0);
        std::copy(e.begin(), e.begin() + n_used, id.begin() + t*n_used);
    }
    ggml_backend_tensor_set(ids, id.data(), 0, ggml_nbytes(ids));
    ggml_backend_graph_compute(gpu, gf);
    ggml_backend_graph_compute(gpu, gf); // the second time as a captured graph

    const std::vector<float> res = floats(out), wu = floats(up), wg = floats(gate);
    double err = 0.0, sum = 0.0;
    size_t bad = 0;
    for (float v : res) { bad += !std::isfinite(v); }
    for (int64_t t = 0; t < n; t += 41) {
        for (int64_t s = 0; s < n_used; ++s) {
            const float * xr = xf.data() + (glu ? t : t*n_used + s)*k;
            for (int64_t r = 0; r < rows; r += 7) {
                const float * a = wu.data() + (id[t*n_used + s]*rows + r)*k, * b = wg.data() + (id[t*n_used + s]*rows + r)*k;
                double va = 0.0, vb = 0.0;
                for (int64_t i = 0; i < k; ++i) { va += double(a[i])*xr[i]; vb += double(b[i])*xr[i]; }
                const double want = glu ? silu(vb)*va : va, d = res[(t*n_used + s)*rows + r] - want;
                err += d*d;
                sum += want*want;
            }
        }
    }
    const double rel = std::sqrt(err/sum);
    const bool ok = bad == 0 && rel < limit;
    printf("experts %s %s, k %d, %d tokens: error %.4f %% (limit %.2f), %zu not finite: %s\n", ggml_type_name(type), glu ? "gate and up" : "one matrix", (int) k, (int) n, 100*rel, 100*limit, bad, ok ? "OK" : "FAILED");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool delta(ggml_backend_t gpu, ggml_backend_t cpu, int64_t n) {
    std::vector<float> res[2];
    for (int b = 0; b < 2; ++b) {
        ggml_backend_t backend = b == 0 ? gpu : cpu;
        ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 16, n), * k = ggml_dup_tensor(ctx, q), * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 32, n);
        ggml_tensor * g = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 32, n), * beta = ggml_dup_tensor(ctx, g), * s = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 128, 32);
        ggml_tensor * out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, s, nullptr, nullptr, nullptr, nullptr, false);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        int seed = 10;
        for (auto & p : { std::pair<ggml_tensor *, float> { q, 0.088f }, { k, 0.088f }, { v, 1.0f }, { g, 0.02f }, { beta, 0.3f }, { s, 0.2f } }) {
            std::vector<float> f = noise(ggml_nelements(p.first), seed++, p.second);
            if (p.first == g)    { for (float & x : f) { x = -std::fabs(x); } }
            if (p.first == beta) { for (float & x : f) { x = 1.0f/(1.0f + std::exp(-x)); } }
            if (p.first == v)    { for (size_t i = f.size()/2; i < f.size()/2 + 40000; ++i) { f[i] *= 500.0f; } } // the scale of the products has to follow
            ggml_backend_tensor_set(p.first, f.data(), 0, ggml_nbytes(p.first));
        }
        ggml_backend_graph_compute(backend, gf);
        res[b] = floats(out);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    double err = 0.0, sum = 0.0;
    for (size_t i = 0; i < res[0].size(); ++i) { err += std::pow(double(res[0][i]) - res[1][i], 2); sum += std::pow(double(res[1][i]), 2); }
    const double rel = std::sqrt(err/sum);
    const bool half = icepick_on("gdn-half"), ran = used("gdn-half");
    const double limit = half ? 0.002 : 0.00005;
    const bool ok = rel < limit && half == ran; // NaN fails too
    printf("delta, %d tokens: %.4f %% from the CPU (limit %.3f), gdn-half %s: %s\n", (int) n, 100*rel, 100*limit, ran ? "ran" : "did not run", ok ? "OK" : "FAILED");
    return ok;
}

// three small layers as in tools/cuda-5090/mm-bench, the result goes to a file
static bool mixer_run(ggml_backend_t gpu, ggml_backend_t cpu, int64_t n, const char * file) {
    const int64_t E = 2048, HC = 4, n_expert = 10, n_used = 8;
    std::vector<ggml_tensor *> ids, shares;
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead()*64, nullptr, true });
    ggml_context * ctx  = ggml_init({ ggml_tensor_overhead()*512 + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx);
    const auto weight = [&](ggml_type type, int64_t a, int64_t b) { return ggml_new_tensor_2d(wctx, type, a, b); };
    ggml_tensor * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, E, HC, n), * res = ggml_scale(ctx, in, 0.5f), * cur = nullptr;
    for (int il = 0; il < 3; ++il) {
        ggml_tensor * xn = ggml_reshape_2d(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, res, 1e-6f), weight(GGML_TYPE_F32, E, HC)), E*HC, n);
        ggml_tensor * lo = ggml_scale(ctx, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E*HC, 256 + HC), xn), 1.0f/HC);
        ggml_tensor * inject = ggml_view_2d(ctx, lo, HC, n, lo->nb[1], 256*sizeof(float));
        ggml_tensor * gate = ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, 256, E*HC), ggml_silu(ctx, ggml_view_2d(ctx, lo, 256, n, lo->nb[1], 0)));
        cur = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, E, HC, n), ggml_reshape_3d(ctx, gate, E, HC, n), 1.0f/HC);
        ggml_build_forward_expand(gf, cur);
        ggml_tensor * mid = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E, 512), cur), ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, E, 512), cur));
        ggml_tensor * x3 = ggml_reshape_3d(ctx, cur, E, 1, n);
        ids.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n));
        shares.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n));
        ggml_tensor * share = ggml_scale(ctx, shares.back(), 0.9f); // a result of the graph, as in the model, so its memory is free for others behind the product
        ggml_build_forward_expand(gf, share);
        ggml_tensor * up   = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, E, 512, n_expert), x3, ids.back());
        ggml_tensor * open = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(wctx, GGML_TYPE_Q4_K, E, 512, n_expert), x3, ids.back());
        ggml_tensor * moe  = ggml_mul(ctx, ggml_mul_mat_id(ctx, ggml_new_tensor_3d(wctx, il == 1 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K, 512, E, n_expert), ggml_swiglu_split(ctx, open, up), ids.back()),
            share);
        ggml_tensor * sum  = nullptr;
        for (int64_t i = 0; i < n_used; ++i) {
            ggml_tensor * one = ggml_view_2d(ctx, moe, E, n, moe->nb[2], i*moe->nb[1]);
            sum = i == 0 ? one : ggml_add(ctx, sum, one);
        }
        ggml_build_forward_expand(gf, sum);
        res = ggml_dsv4_hc_post(ctx, ggml_add(ctx, sum, ggml_mul_mat(ctx, weight(GGML_TYPE_Q8_0, 512, E), mid)), res, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), nullptr);
    }
    ggml_tensor * outs[] = { ggml_scale(ctx, cur, 1.0f), ggml_scale(ctx, res, 1.0f) };
    for (ggml_tensor * t : outs) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int seed = 30;
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t), ++seed) {
        if (t->type == GGML_TYPE_F32) {
            std::vector<float> f = noise(ggml_nelements(t), seed, 0.1f);
            for (float & v : f) { v += 1.0f; }
            ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        } else {
            set_weights(t, seed);
        }
    }
    ggml_backend_t backends[] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    std::vector<ggml_tensor *> inputs = ids;
    inputs.insert(inputs.end(), shares.begin(), shares.end());
    inputs.push_back(in);
    for (ggml_tensor * t : inputs) {
        ggml_set_input(t);
        ggml_set_output(t);
        ggml_backend_sched_set_tensor_backend(sched, t, gpu);
    }
    if (!ggml_backend_sched_alloc_graph(sched, gf)) { printf("not enough GPU memory\n"); return false; }
    std::vector<float> f = noise(ggml_nelements(in), 29, 1.0f);
    if (getenv("TEST_NUDGE")) { for (size_t i = 0; i < f.size(); ++i) { f[i] *= i % 2 ? 1.0f + 1.2e-7f : 1.0f - 6e-8f; } } // one step of a float: how much rounding alone moves the result
    ggml_backend_tensor_set(in, f.data(), 0, ggml_nbytes(in));
    std::mt19937 rng(28);
    for (size_t l = 0; l < ids.size(); ++l) {
        std::vector<int32_t> id(n_used*n), e(n_expert);
        std::vector<float>   sh(n_used*n);
        for (int64_t t = 0; t < n; ++t) {
            for (int64_t i = 0; i < n_expert; ++i) { e[i] = (int32_t) i; }
            std::shuffle(e.begin(), e.end(), rng);
            std::copy(e.begin(), e.begin() + n_used, id.begin() + t*n_used);
            float all = 0.0f;
            for (int64_t i = 0; i < n_used; ++i) { all += sh[t*n_used + i] = 1.0f + rng() % 100; }
            for (int64_t i = 0; i < n_used; ++i) { sh[t*n_used + i] /= all; }
        }
        ggml_backend_tensor_set(ids[l], id.data(), 0, ggml_nbytes(ids[l]));
        ggml_backend_tensor_set(shares[l], sh.data(), 0, ggml_nbytes(shares[l]));
    }
    std::vector<float> first;
    for (int i = 0; i < 4; ++i) {
        ggml_backend_sched_graph_compute(sched, gf);
        std::vector<float> r;
        for (ggml_tensor * t : outs) { const std::vector<float> o = floats(t); r.insert(r.end(), o.begin(), o.end()); }
        if (i == 0) { first = r; }
        if (memcmp(first.data(), r.data(), r.size()*sizeof(float)) != 0) { printf("run %d has other bits than the first one\n", i); return false; }
    }
    FILE * h = fopen(file, "wb");
    fwrite(first.data(), 4, first.size(), h);
    fclose(h);
    if (!getenv("ICEPICK_OFF") && !used("experts-sum")) { printf("experts-sum did not run\n"); return false; }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ggml_free(wctx);
    return true;
}

static std::vector<float> read_file(const std::string & file) {
    std::vector<float> v;
    if (FILE * h = fopen(file.c_str(), "rb")) {
        fseek(h, 0, SEEK_END);
        v.resize(ftell(h)/4);
        rewind(h);
        if (fread(v.data(), 4, v.size(), h) != v.size()) { v.clear(); }
        fclose(h);
    }
    return v;
}

int main(int argc, char ** argv) {
    ggml_log_set(on_log, nullptr);
    ggml_backend_load_all();
    if (getenv("BACKEND_PATH")) { ggml_backend_load_all_from_path(getenv("BACKEND_PATH")); }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev || g_log.find("compute capability 12.0") == std::string::npos) {
        printf("no GPU of compute capability 12.0, nothing to test\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr), cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (argc == 4 && std::string(argv[1]) == "--mixer") {
        return mixer_run(gpu, cpu, atoi(argv[2]), argv[3]) ? 0 : 1;
    }
    bool ok = true;
    const double limit = icepick_on("experts-i8") ? 0.04 : 0.002; // INT8 with one scale per 128 values: 2.5 to 3.2 % measured
    ok &= experts(gpu, GGML_TYPE_Q4_K, true,  2048,  128, 1536, limit);
    ok &= experts(gpu, GGML_TYPE_Q5_K, true,  2048,  128, 1600, limit);
    ok &= experts(gpu, GGML_TYPE_Q6_K, false,  512, 1024, 2048, limit);
    ok &= experts(gpu, GGML_TYPE_Q5_K, false,  512,  256, 4096, limit);
    ok &= experts(gpu, GGML_TYPE_Q4_K, false,  512,  256, 1537, limit);
    ok &= delta(gpu, cpu, 1024) & delta(gpu, cpu, 2087);
    for (const int n : { 1600, 2048, 4096 }) {
        // The rounding to 8 bit and three layers that multiply make much of little: v04-a moves its own result by 0.5 % when the input changes by one step of a
        // float. So that is measured too, and it is the measure for what the parts and the sum may change.
        const std::string base = "test-prompt-blocks-" + std::to_string(n), me = std::string("\"") + argv[0] + "\" --mixer " + std::to_string(n) + " ", plain = "ICEPICK_OFF=mixer-parts,experts-sum ";
        const int rc = system((me + base + ".a").c_str()) | system((plain + me + base + ".b").c_str()) | system(("TEST_NUDGE=1 " + plain + me + base + ".c").c_str());
        const std::vector<float> a = read_file(base + ".a"), b = read_file(base + ".b"), c = read_file(base + ".c");
        const bool whole = !a.empty() && a.size() == b.size() && a.size() == c.size();
        const auto distance = [&](const std::vector<float> & x) {
            double err = 0.0, sum = 0.0;
            for (size_t i = 0; whole && i < b.size(); ++i) { err += std::pow(double(x[i]) - b[i], 2); sum += std::pow(double(b[i]), 2); }
            return std::sqrt(err/sum);
        };
        const double rel = distance(a), nudge = distance(c);
        const bool good = rc == 0 && whole && rel < 3.0*nudge + 1e-5; // NaN fails too
        printf("mixer and experts, %d tokens: in parts and with the sum inside against one go %.4f %%, one step of a float in the input %.4f %%: %s\n", n, 100*rel, 100*nudge, good ? "OK" : "FAILED");
        ok &= good;
        for (const char * e : { ".a", ".b", ".c" }) { remove((base + e).c_str()); }
    }
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    printf(ok ? "all good\n" : "FAILED\n");
    return ok ? 0 : 1;
}
