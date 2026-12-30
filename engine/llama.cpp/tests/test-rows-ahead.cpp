// rows-ahead: scattered rows of a large table have the same bits with and without the prefetch, and it is really used.
//   test-rows-ahead bench [MiB]: the time to read them, with and without it

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int n_logged = 0;

static void on_log(ggml_log_level, const char * text, void *) {
    n_logged += strstr(text, "rows-ahead") != nullptr;
}

struct table {
    ggml_context_ptr        ctx { ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }) };
    ggml_backend_ptr        cpu { ggml_backend_cpu_init() };
    ggml_tensor *           t;
    ggml_backend_buffer_ptr buf;

    table(ggml_type type, int64_t n_col, size_t size) {
        t = ggml_new_tensor_2d(ctx.get(), type, n_col, size/ggml_row_size(type, n_col));
        ggml_set_name(t, "table");
        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
        // valid rows that differ from each other, quantized once and copied
        const int n_src = 257;
        std::mt19937 rng(1);
        std::normal_distribution<float> dist;
        std::vector<float> f(n_src*n_col);
        for (float & v : f) {
            v = dist(rng);
        }
        std::vector<char> q(n_src*t->nb[1]);
        ggml_quantize_chunk(type, f.data(), q.data(), 0, n_src, n_col, nullptr);
        for (int64_t i = 0; i < t->ne[1]; i += n_src) {
            memcpy((char *) t->data + i*t->nb[1], q.data(), std::min<int64_t>(n_src, t->ne[1] - i)*t->nb[1]);
        }
    }

    // returns the best and the median time in us
    std::pair<double, double> read(int n_rows, int n_threads, int n_times, int seed, std::vector<float> * out = nullptr) {
        ggml_context_ptr c(ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_tensor * ids = ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, n_rows);
        ggml_tensor * res = ggml_get_rows(c.get(), t, ids);
        ggml_cgraph * g   = ggml_new_graph(c.get());
        ggml_build_forward_expand(g, res);
        ggml_backend_buffer_ptr b(ggml_backend_alloc_ctx_tensors(c.get(), cpu.get()));
        ggml_backend_cpu_set_n_threads(cpu.get(), n_threads);
        std::mt19937 rng(seed);
        std::vector<double> us;
        for (int i = 0; i < n_times; ++i) {
            for (int k = 0; k < n_rows; ++k) { // other rows each time, so that no cache has them
                ((int32_t *) ids->data)[k] = rng() % t->ne[1];
            }
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(cpu.get(), g);
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (out) {
            out->assign((float *) res->data, (float *) res->data + ggml_nelements(res));
            // the reference: each row alone
            std::vector<float> row(t->ne[0]);
            for (int k = 0; k < n_rows; ++k) {
                ggml_get_type_traits(t->type)->to_float((char *) t->data + ((int32_t *) ids->data)[k]*t->nb[1], row.data(), t->ne[0]);
                if (memcmp(row.data(), out->data() + k*t->ne[0], row.size()*sizeof(float)) != 0) {
                    printf("FAILED: row %d of %d differs\n", k, n_rows);
                    exit(1);
                }
            }
        }
        std::sort(us.begin(), us.end());
        return { us[0], us[us.size()/2] };
    }
};

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc > 1 && strcmp(argv[1], "bench") == 0) {
        const char * off = getenv("ICEPICK_OFF");
        table t(GGML_TYPE_Q8_0, 384, (size_t) (argc > 2 ? atoi(argv[2]) : 2048)*1024*1024);
        for (const int n_tokens : { 3, 65, 1024 }) {
            const auto [best, median] = t.read(16*n_tokens, n_tokens < 128 ? 1 : 4, n_tokens == 1024 ? 200 : 2000, n_tokens);
            printf("%4d tokens: %8.1f us median, %8.1f best   ICEPICK_OFF=%s\n", n_tokens, median, best, off ? off : "");
        }
        return 0;
    }

    ggml_log_set(on_log, nullptr);
    std::vector<float> out;
    // a table that the cache of the CPU can hold, and long rows, which the CPU reads ahead itself: as before
    for (const auto & [n_col, mib] : { std::make_pair(512, 63), std::make_pair(1024, 65) }) {
        table t(GGML_TYPE_Q8_0, n_col, (size_t) mib*1024*1024);
        for (const int n : { 1, 17, 1040 }) {
            t.read(n, 1, 3, n, &out);
        }
        if (n_logged != 0) {
            printf("FAILED: rows-ahead is used for %d MiB with rows of %zu bytes\n", mib, t.t->nb[1]);
            return 1;
        }
    }
    for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        table t(type, 512, 65*1024*1024);
        for (const int n : { 1, 2, 3, 15, 16, 17, 31, 32, 33, 48, 1040, 16*1024 }) {
            for (const int n_threads : { 1, 3 }) {
                t.read(n, n_threads, 3, n, &out);
            }
        }
    }
    const int n_large = n_logged;
    printf("the rows have the same bits, %d log line\n", n_large);
    if (n_large != 1) { // once per process, and only for a large table
        printf("FAILED: rows-ahead is not used\n");
        return 1;
    }
    printf("OK\n");
    return 0;
}
