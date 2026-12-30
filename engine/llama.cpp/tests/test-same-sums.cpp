// GGML_HINT_SAME_SUMS: on CUDA a column of a matrix product, and a question of a look back, gets the same bits with 8 columns and with 9 to 16,
// so the scores of a token do not depend on the length of the draft that it is checked with.
//
//   test-same-sums                          the jobs of Muse with random weights, skipped without a CUDA device
//   test-same-sums <model> <text file>      the scores of a whole model: the same text in pieces of 8 and of other sizes

#include "common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "../ggml/src/ggml-same-sums.h"
#include "llama-cpp.h"
#include "llama.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// a weight matrix of random rows. Quantizing is slow, so it holds the same 96 rows again and again, a tile of 32 rows never sees two equal ones
static std::vector<uint8_t> random_weights(ggml_type type, int64_t n_per_row, int64_t n_rows, std::mt19937 & gen) {
    const int64_t n_unique = 96;
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> values(n_per_row*n_unique);
    for (auto & v : values) {
        v = dist(gen);
    }
    const size_t row = ggml_row_size(type, n_per_row);
    std::vector<uint8_t> unique(row*n_unique);
    ggml_quantize_chunk(type, values.data(), unique.data(), 0, n_unique, n_per_row, nullptr);
    std::vector<uint8_t> res(row*n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        memcpy(res.data() + i*row, unique.data() + (i % n_unique)*row, row);
    }
    return res;
}

// the product with columns [first, first + n) of x. prec: of the converted x, only NVFP4 has a choice
static std::vector<float> product(ggml_backend_t backend, ggml_tensor * w, ggml_prec prec, const std::vector<float> & x, int first, int n, bool hint, double * ms = nullptr) {
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * y   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[0], n);
    ggml_tensor * one = w->type == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1) : nullptr; // the scale of the matrix
    ggml_tensor * out = ggml_mul_mat_ext(ctx.get(), w, y, one, nullptr);
    if (prec != GGML_PREC_UNDEFINED) {
        assert(ggml_prec_set_src(out, prec, 1));
    }
    if (hint) {
        ggml_mul_mat_set_hint(out, GGML_HINT_SAME_SUMS);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    assert(buf);
    ggml_backend_tensor_set(y, x.data() + first*w->ne[0], 0, ggml_nbytes(y));
    if (one) {
        const float value = 1.0f;
        ggml_backend_tensor_set(one, &value, 0, sizeof(value));
    }
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    if (ms) {
        const int n_runs = 300;
        const int64_t t_start = ggml_time_us();
        for (int i = 0; i < n_runs; ++i) {
            ggml_backend_graph_compute_async(backend, gf);
        }
        ggml_backend_synchronize(backend);
        *ms = (ggml_time_us() - t_start)/1000.0/n_runs;
    }
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

// the look back of Muse, 32 heads that share 2 of the cache, for the questions [first, first + n) of q
static std::vector<float> look_back(ggml_backend_t backend, ggml_tensor * k, ggml_tensor * v, const std::vector<float> & q, int first, int n, bool same_sums, double * ms) {
    const int64_t n_kv = k->ne[1];
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * qs   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 128, 32, n); // as the model has it: heads before tokens
    ggml_tensor * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n_kv, n);
    ggml_tensor * out  = ggml_flash_attn_ext(ctx.get(), ggml_permute(ctx.get(), qs, 0, 2, 1, 3), k, v, mask, 1.0f/std::sqrt(128.0f), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    out->op_params[GGML_FLASH_ATTN_SAME_SUMS] = same_sums;
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    assert(buf);
    ggml_backend_tensor_set(qs, q.data() + (size_t) first*128*32, 0, ggml_nbytes(qs));
    // the last 40 cells: each question sees one cell more than the one before
    std::vector<ggml_fp16_t> m(n_kv*n);
    for (int i = 0; i < n; ++i) {
        for (int64_t c = 0; c < n_kv; ++c) {
            m[i*n_kv + c] = ggml_fp32_to_fp16(c <= n_kv - 40 + first + i ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    const int n_runs = 300;
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_runs; ++i) {
        ggml_backend_graph_compute_async(backend, gf);
    }
    ggml_backend_synchronize(backend);
    *ms = (ggml_time_us() - t_start)/1000.0/n_runs;
    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    return res;
}

static int test_look_back(ggml_backend_t backend, std::mt19937 & gen) {
    int n_bad = 0;
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> q(16*128*32);
    for (auto & x : q) {
        x = dist(gen);
    }
    for (const int64_t n_kv : { 1024, 3072, 8192, 24576, 65536 }) {
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*4, nullptr, true }));
        ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, n_kv, 2);
        ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 128, n_kv, 2);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        assert(buf);
        std::vector<ggml_fp16_t> cells(ggml_nelements(k));
        for (ggml_tensor * t : { k, v }) {
            for (auto & x : cells) {
                x = ggml_fp32_to_fp16(dist(gen));
            }
            ggml_backend_tensor_set(t, cells.data(), 0, ggml_nbytes(t));
        }
        double ms_ref = 0.0;
        std::vector<float> ref = look_back(backend, k, v, q, 0, 8, false, &ms_ref);
        const auto second = look_back(backend, k, v, q, 8, 8, false, &ms_ref);
        ref.insert(ref.end(), second.begin(), second.end());
        printf("look back over %5d cells, 8 questions: %.4f ms\n", (int) n_kv, ms_ref);
        for (const int n : { 9, 16 }) {
            double ms[2];
            double same[2];
            for (const bool hint : { false, true }) {
                const auto res = look_back(backend, k, v, q, 0, n, hint, &ms[hint]);
                int64_t n_same = 0;
                for (size_t i = 0; i < res.size(); ++i) {
                    assert(std::isfinite(res[i]));
                    n_same += memcmp(&res[i], &ref[i], sizeof(float)) == 0;
                }
                same[hint] = (double) n_same/res.size();
            }
            printf("look back over %5d cells, %2d questions: same bits %6.2f %% without the hint (%.4f ms), %6.2f %% with it (%.4f ms)\n",
                    (int) n_kv, n, 100.0*same[0], ms[0], 100.0*same[1], ms[1]);
            n_bad += same[1] != 1.0;
        }
    }
    return n_bad;
}

static int test_products() {
    ggml_backend_load_all();
    ggml_backend_ptr backend;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), "CUDA", 4) == 0) {
            backend.reset(ggml_backend_dev_init(dev, nullptr));
            break;
        }
    }
    if (!backend) {
        printf("no CUDA device, nothing to test\n");
        return 0;
    }

    std::mt19937 gen(7);
    int n_bad = 0;
    // up and gate, down, output of the look back, its gate and its questions, a part of the word list
    const int64_t shapes[][2] = { { 6656, 19968 }, { 19968, 6656 }, { 4096, 6656 }, { 6656, 4096 }, { 6656, 32000 } };
    // the attention of an NVFP4 file asks for 8-bit inputs, its feed-forward part was trained with 4-bit ones
    struct { ggml_type type; ggml_prec prec; const char * name; } kinds[] = {
        { GGML_TYPE_Q4_K,  GGML_PREC_UNDEFINED, "Q4_K" }, { GGML_TYPE_NVFP4, GGML_PREC_Q8, "NVFP4 q8" }, { GGML_TYPE_NVFP4, GGML_PREC_Q4, "NVFP4 q4" },
    };
    for (const auto & kind : kinds) {
        for (const auto & [n_per_row, n_rows] : shapes) {
            ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*2, nullptr, true }));
            ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), kind.type, n_per_row, n_rows);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
            assert(buf);
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            const auto weights = random_weights(kind.type, n_per_row, n_rows, gen);
            ggml_backend_tensor_set(w, weights.data(), 0, weights.size());

            std::vector<float> x(16*n_per_row);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (auto & v : x) {
                v = dist(gen);
            }

            // the reference: all columns in pieces of 8
            std::vector<float> ref = product(backend.get(), w, kind.prec, x, 0, 8, false);
            const auto second = product(backend.get(), w, kind.prec, x, 8, 8, false);
            ref.insert(ref.end(), second.begin(), second.end());

            for (const int n : { 5, 8, 9, 12, 15, 16 }) {
                const auto same = [&](bool hint, double * ms) {
                    const auto res = product(backend.get(), w, kind.prec, x, 0, n, hint, ms);
                    int64_t n_same = 0;
                    for (size_t i = 0; i < res.size(); ++i) {
                        n_same += memcmp(&res[i], &ref[i], sizeof(float)) == 0;
                    }
                    return (double) n_same/res.size();
                };
                double ms_plain = 0.0;
                double ms_hint  = 0.0;
                const double plain = same(false, &ms_plain);
                const double hint  = same(true,  &ms_hint);
                printf("%-8s %5d x %5d, %2d columns: same bits %6.2f %% without the hint (%.4f ms), %6.2f %% with it (%.4f ms)\n",
                        kind.name, (int) n_per_row, (int) n_rows, n, 100.0*plain, ms_plain, 100.0*hint, ms_hint);
                n_bad += hint != 1.0;
            }
        }
    }
    n_bad += test_look_back(backend.get(), gen);
    printf(n_bad == 0 ? "OK\n" : "%d cases differ\n", n_bad);
    return n_bad == 0 ? 0 : 1;
}

static int test_model(int argc, char ** argv) {
    common_params params;
    params.model.path      = argv[1];
    params.n_gpu_layers    = 99;
    params.n_ctx           = 65536;
    params.n_batch         = 4096;
    params.n_ubatch        = 1024;
    params.n_parallel      = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.warmup          = false;
    params.cpuparams.n_threads       = 4;
    params.cpuparams_batch.n_threads = 16;

    std::ifstream file(argv[2]);
    std::stringstream text;
    text << file.rdbuf();

    llama_backend_init();
    ggml_backend_load_all();
    llama_model_ptr model(llama_model_load_from_file(argv[1], common_model_params_to_llama(params)));
    assert(model);
    llama_context_ptr ctx(llama_init_from_model(model.get(), common_context_params_to_llama(params)));
    assert(ctx);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    const llama_tokens tokens = common_tokenize(ctx.get(), text.str(), true, false);
    const int n_check = argc > 4 ? atoi(argv[4]) : 480; // tokens compared, a multiple of 8
    const int n_start = std::min<int>(argc > 3 ? atoi(argv[3]) : 3000, (int) tokens.size() - n_check - 32);
    assert(n_start > 0);
    printf("%d tokens, the first %d are read as a prompt, then %d are compared\n", (int) tokens.size(), n_start, n_check);

    common_batch batch(ctx.get());
    auto * mem = llama_get_memory(ctx.get());
    std::vector<float> ref((size_t) n_check*n_vocab);
    int n_bad = 0;
    // 8 twice: does the reference repeat itself? 65: a copied draft, 1 and 3: other kernels, for comparison only
    for (const int piece : { 8, 8, 16, 9, 12, 15, 5, 1, 3, 24, 65 }) {
        static bool first = true;
        // the same way to the start for every size, or the cells of the cache could be in another order
        llama_memory_clear(mem, true);
        for (int i = 0; i < n_start; i += 1024) {
            batch.clear();
            for (int k = i; k < std::min(i + 1024, n_start); ++k) {
                batch.add(tokens[k], k, 0, k == n_start - 1);
            }
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        int64_t n_same = 0;
        int     n_top  = 0;
        float   d_max  = 0.0f;
        double  t_sum  = 0.0;
        int     n_steps = 0;
        for (int i = 0; i < n_check; i += piece) {
            // like a draft of which the target takes a part: tokens behind the text are read too and taken back
            const int n = piece;
            batch.clear();
            for (int k = 0; k < n; ++k) {
                batch.add(tokens[n_start + i + k], n_start + i + k, 0, true);
            }
            const int64_t t_start = ggml_time_us();
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            llama_synchronize(ctx.get());
            if (i > 0) {
                t_sum += (ggml_time_us() - t_start)/1000.0;
                n_steps++;
            }
            for (int k = 0; k < n && i + k < n_check; ++k) {
                const float * row = llama_get_logits_ith(ctx.get(), k);
                float * r = ref.data() + (size_t) (i + k)*n_vocab;
                if (first) {
                    memcpy(r, row, n_vocab*sizeof(float));
                    n_same++;
                    n_top++;
                    continue;
                }
                n_same += memcmp(r, row, n_vocab*sizeof(float)) == 0;
                n_top  += std::max_element(r, r + n_vocab) - r == std::max_element(row, row + n_vocab) - row;
                for (int v = 0; v < n_vocab; ++v) {
                    d_max = std::max(d_max, std::fabs(r[v] - row[v]));
                }
            }
        }
        first = false;
        const bool must = piece >= 4 && piece <= 16;
        printf("pieces of %2d: %4d of %d places have the same bits, %4d the same best word, largest difference %.6f, %.3f ms per piece%s\n",
                piece, (int) n_same, n_check, n_top, d_max, t_sum/std::max(n_steps, 1), must && n_same != n_check ? "  NOT THE SAME" : "");
        fflush(stdout);
        n_bad += must && n_same != n_check;
    }

    // time of one step by its number of columns: a draft is read, all but the first two tokens are taken back
    printf("columns: ms per step\n");
    for (int n = 1; n <= 24; ++n) {
        std::vector<double> ms;
        int pos = n_start;
        for (int i = 0; i < 40; ++i) {
            llama_memory_seq_rm(mem, 0, pos, -1);
            batch.clear();
            for (int k = 0; k < n; ++k) {
                batch.add(tokens[pos + k], pos + k, 0, true);
            }
            const int64_t t_start = ggml_time_us();
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            llama_synchronize(ctx.get());
            ms.push_back((ggml_time_us() - t_start)/1000.0);
            pos += std::min(n, 2);
        }
        std::sort(ms.begin() + 5, ms.end());
        printf("%2d: %.3f\n", n, ms[5 + 17]);
    }
    printf(n_bad == 0 ? "OK\n" : "%d sizes differ\n", n_bad);
    return n_bad == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    ggml_time_init();
    return argc >= 3 ? test_model(argc, argv) : test_products();
}
