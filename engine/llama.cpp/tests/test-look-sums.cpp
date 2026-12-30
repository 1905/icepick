// The look back against exact arithmetic. Its FP16 sums over a whole long text lose small parts when the attention is spread over many words (look-sums), so this test makes
// it as flat as possible: scores near zero, values with a mean. The shapes are those of our two models:
//   muse:   1,024 tokens, 32 heads of 128 on 2 heads of keys, the whole text      window: the same with 3,072 cells, a third of them hidden
//   qwen4:  groups of 8 tokens with a list of old words for each group, 256 values per head. It keeps the old sums, its lists are short enough
// It fails with ICEPICK_OFF=look-sums on an RTX 5090. Ampere and Ada have these kernels too. Without such a card there is nothing to check.
//   test-look-sums [cells of the long text, default 65536]
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "icepick-test-cards.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct shape { const char * name; int d, heads, kv_heads, tokens, groups, cells, list, hidden; };

static bool check(ggml_backend_t backend, const shape & s, const double limit) {
    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    const bool rows = s.list > 0;
    const int  seen = rows ? s.list : s.cells;
    ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, s.d, s.tokens, s.heads, s.groups);
    ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, s.d, s.cells, s.kv_heads);
    ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, s.d, s.cells, s.kv_heads);
    ggml_tensor * m = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, seen, s.tokens, 1, s.groups);
    ggml_tensor * r = rows ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, s.list, s.groups) : nullptr;
    const float scale = 1.0f/sqrtf(float(s.d));
    ggml_tensor * out = rows ? ggml_flash_attn_ext_rows(ctx.get(), q, k, v, m, r, scale, 0.0f, 0.0f) : ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, 0.0f);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    auto fill16 = [&](ggml_tensor * t, float mean, float dev) {
        std::vector<ggml_fp16_t> x(ggml_nelements(t));
        for (auto & e : x) { e = ggml_fp32_to_fp16(mean + dev*normal(rng)); }
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
        return x;
    };
    std::vector<float> qx(ggml_nelements(q));
    for (auto & e : qx) { e = 0.3f*normal(rng); }
    ggml_backend_tensor_set(q, qx.data(), 0, ggml_nbytes(q));
    const auto kx = fill16(k, 0.0f, 1.0f);
    const auto vx = fill16(v, 0.4f, 1.0f);
    std::vector<ggml_fp16_t> mx(ggml_nelements(m), ggml_fp32_to_fp16(0.0f));
    for (size_t i = 0; i < mx.size(); ++i) {
        if (int(i % seen) < s.hidden) { mx[i] = ggml_fp32_to_fp16(-INFINITY); }
    }
    ggml_backend_tensor_set(m, mx.data(), 0, ggml_nbytes(m));
    std::vector<int32_t> rx;
    if (rows) {
        for (int g = 0; g < s.groups; ++g) {
            for (int i = 0; i < s.list; ++i) { rx.push_back(int((int64_t(i)*s.cells + 7*g)/s.list % s.cells)); }
        }
        ggml_backend_tensor_set(r, rx.data(), 0, ggml_nbytes(r));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> x(ggml_nelements(out));
    ggml_backend_tensor_get(out, x.data(), 0, ggml_nbytes(out));

    // 12 columns are enough, each of them sums over all words
    double e2 = 0, y2 = 0, xy = 0;
    for (int c = 0; c < 12; ++c) {
        const int g = c*s.groups/12, t = c*s.tokens/12, h = (c*5) % s.heads, z = h/(s.heads/s.kv_heads);
        const float * qc = &qx[((size_t(g)*s.heads + h)*s.tokens + t)*s.d];
        std::vector<double> y(s.d), w(seen);
        double sum = 0;
        for (int i = s.hidden; i < seen; ++i) {
            const size_t at = (size_t(z)*s.cells + (rows ? rx[size_t(g)*s.list + i] : i))*s.d;
            double p = 0;
            for (int d = 0; d < s.d; ++d) { p += double(scale)*qc[d]*ggml_fp16_to_fp32(kx[at + d]); }
            p = exp(p);
            sum += p;
            for (int d = 0; d < s.d; ++d) { y[d] += p*ggml_fp16_to_fp32(vx[at + d]); }
        }
        const float * xc = &x[((size_t(g)*s.tokens + t)*s.heads + h)*s.d];
        for (int d = 0; d < s.d; ++d) {
            const double exact = y[d]/sum;
            e2 += (xc[d] - exact)*(xc[d] - exact);
            y2 += exact*exact;
            xy += exact*xc[d];
        }
    }
    const double err = sqrt(e2/y2);
    const bool   ok  = err < limit; // false for NaN
    printf("%-7s %6d words: error %.5f, size %.5f, limit %.4f: %s\n", s.name, seen - s.hidden, err, xy/y2, limit, ok ? "ok" : "FAILED");
    return ok;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev || !(strstr(ggml_backend_dev_description(dev), "RTX 5090") || icepick_test_ampere_ada(ggml_backend_dev_description(dev)))) {
        printf("skipped: the look back with FP32 totals is for an RTX 5090, Ampere and Ada\n");
        return 0;
    }
    const int cells = argc > 1 ? atoi(argv[1]) : 65536;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    const shape shapes[] = {
        { "muse",   128, 32, 2, 1024,   1, cells,     0,    0 },
        { "muse8",  128, 32, 2,    8,   1, cells,     0,    0 }, // keeps the old sums
        { "window", 128, 32, 2, 1024,   1,  3072,     0, 1024 },
        { "qwen4",  256, 16, 2,    8, 128, 32768, 12288,    0 },
    };
    int n_bad = 0;
    for (const shape & s : shapes) { n_bad += !check(backend.get(), s, 0.003); }
    printf("%d failed\n", n_bad);
    return n_bad != 0;
}
