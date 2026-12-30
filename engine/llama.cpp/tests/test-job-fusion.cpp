// Joining GPU jobs and sharing converted rows must not change a bit of the result.
//
// Each graph holds one pattern of the qwen4exp layers with the sizes of Qwen4-35B-A3B. It runs twice on the first GPU:
// as a whole, where the backend joins jobs, and with an eval callback that computes every node alone, where it cannot.
// All outputs have to be the same bit for bit. A third run as a whole has the joins of qwen4-tail.cu switched off, so it runs
// the jobs that the engine ran before them. For patterns with joined_before only this one is the reference. The whole graph runs several times with new inputs and one allocation,
// so that a captured graph is replayed too, and graphs with other row counts run on the same scheduler in between.
// Without a GPU the CPU runs the same graphs, which only checks that they are valid and do not compute NaN.
//
//   test-job-fusion [name]          run only the patterns that contain name
//   test-job-fusion --time [name]   time whole graphs instead and print a hash of their outputs, see tools/cuda-5090/tail-bench.sh
//   test-job-fusion --diagnose <file> [name]   print which values differ, and write the results of the whole graphs to a file
//   test-job-fusion --same-rows [name]         a token gets the same bits in a step with 5 to 8 tokens as in one with 3, see row-groups
//   test-job-fusion --compare <file> <file>    compare two such files, for example with and without ICEPICK_OFF=router-top8

#include "qwen4exp-jobs.h"
#include "../ggml/src/ggml-draft-rows.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "icepick-test-cards.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

static void set_random(ggml_tensor * t, std::mt19937 & rng, int limit, float scale = 1.0f) {
    if (limit > 0) {
        std::vector<int64_t> v(ggml_nelements(t));
        std::vector<int32_t> perm(limit);
        for (int i = 0; i < limit; ++i) {
            perm[i] = i;
        }
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            // only the places that the row uses
            for (int64_t i = 0; i < std::min<int64_t>(t->ne[0], limit); ++i) {
                std::swap(perm[i], perm[i + rng() % (limit - i)]);
            }
            for (int64_t i = 0; i < t->ne[0]; ++i) {
                v[r*t->ne[0] + i] = perm[i % limit];
            }
        }
        if (t->type == GGML_TYPE_I64) {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<int32_t> v32(v.begin(), v.end());
            ggml_backend_tensor_set(t, v32.data(), 0, ggml_nbytes(t));
        }
        return;
    }

    // values of very different sizes in one block, and blocks of zeros, from a pool that is made once
    static const std::vector<float> pool = [] {
        std::mt19937 gen(1);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> v(1000003);
        for (size_t i = 0; i < v.size(); ++i) {
            // the factor gives a mean square of about 1. Much larger values overflow the F16 scales of the q8_1 rows on the GPU.
            v[i] = i/32 % 37 == 5 ? 0.0f : 0.02f*dist(gen)*std::exp(2.0f*dist(gen));
        }
        return v;
    }();
    std::vector<float> v(ggml_nelements(t));
    size_t pos = rng() % pool.size();
    for (float & f : v) {
        f   = scale*pool[pos];
        pos = pos + 1 == pool.size() ? 0 : pos + 1;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    std::vector<float>   imatrix(t->ne[0], 1.0f);
    ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], imatrix.data());
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// the weights of a pattern do not depend on the rows, quantize them once
static void set_weight(ggml_tensor * t, int idx, const char * name) {
    static std::map<std::string, std::vector<uint8_t>> cache;
    const std::string key = std::string(name) + " " + std::to_string(idx) + " " + ggml_type_name(t->type) + " " + std::to_string(t->ne[0]) + " " + std::to_string(t->ne[1]);
    std::vector<uint8_t> & data = cache[key];
    if (data.empty()) {
        std::mt19937 rng(idx + 1);
        // a row of 2048 values around 1 adds up to about 45. Small weights keep the input of a sigmoid or a softmax near 1.
        set_random(t, rng, 0, strcmp(ggml_get_name(t), "small") == 0 ? 0.1f : strcmp(ggml_get_name(t), "smaller") == 0 ? 0.02f : 1.0f);
        data.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
    } else {
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
}

struct graph {
    ggml_context_ptr ctx;
    ggml_context_ptr ctx_w;
    ggml_backend_buffer_ptr buf_w;
    std::unique_ptr<qwen4exp_builder> b;
};

// draft: the matmuls have the mark of a batch that checks a draft, see ggml-draft-rows.h
static graph make_graph(const qwen4exp_pattern & p, int64_t n, ggml_backend_t backend, const bool draft = false) {
    graph g;
    const ggml_init_params params = { 1024*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx.reset(ggml_init(params));
    g.ctx_w.reset(ggml_init(params));
    g.b.reset(new qwen4exp_builder{ g.ctx.get(), g.ctx_w.get(), ggml_new_graph(g.ctx.get()), n, {}, {}, {} });
    p.build(*g.b);
    for (int i = 0; draft && i < ggml_graph_n_nodes(g.b->gf); ++i) {
        ggml_tensor * node = ggml_graph_node(g.b->gf, i);
        if (node->op == GGML_OP_MUL_MAT) {
            node->op_params[GGML_MUL_MAT_DRAFT_ROWS] = 1;
        }
    }
    // a pattern without weights still needs a buffer
    ggml_new_tensor_1d(g.ctx_w.get(), GGML_TYPE_F32, 32);
    g.buf_w.reset(ggml_backend_alloc_ctx_tensors(g.ctx_w.get(), backend));
    ggml_backend_buffer_set_usage(g.buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int idx = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(g.ctx_w.get()); t; t = ggml_get_next_tensor(g.ctx_w.get(), t)) {
        set_weight(t, idx++, p.name);
    }
    return g;
}

// the first ids of a gather are rows that the same graph writes
static void link_ids(const qwen4exp_builder & b) {
    for (const auto & [ids, written] : b.linked) {
        std::vector<int64_t> rows(ggml_nelements(written));
        ggml_backend_tensor_get(written, rows.data(), 0, ggml_nbytes(written));
        const std::vector<int32_t> first(rows.begin(), rows.begin() + std::min((int64_t) rows.size(), ggml_nelements(ids)));
        ggml_backend_tensor_set(ids, first.data(), 0, first.size()*sizeof(int32_t));
    }
}

static void set_inputs(const qwen4exp_builder & b, unsigned seed) {
    std::mt19937 rng(seed);
    for (ggml_tensor * t : b.inputs) {
        const auto it = std::find_if(b.ids.begin(), b.ids.end(), [&](const auto & e) { return e.first == t; });
        set_random(t, rng, it == b.ids.end() ? 0 : it->second);
    }
    link_ids(b);
}

static std::vector<uint8_t> get_outputs(const qwen4exp_builder & b) {
    std::vector<uint8_t> res;
    for (ggml_tensor * t : b.outs) {
        const size_t pos = res.size();
        res.resize(pos + ggml_nbytes(t));
        ggml_backend_tensor_get(t, res.data() + pos, 0, ggml_nbytes(t));
    }
    return res;
}

static int first_output(const qwen4exp_builder & b, size_t pos) {
    for (size_t i = 0; i < b.outs.size(); ++i) {
        if (pos < ggml_nbytes(b.outs[i])) {
            return (int) i;
        }
        pos -= ggml_nbytes(b.outs[i]);
    }
    return -1;
}

// the time of one graph as a replayed CUDA graph. Two runs with the same hash computed the same bits.
static int time_patterns(const std::vector<ggml_backend_t> & backends, const char * name) {
    using clock = std::chrono::steady_clock;
    const auto us_since = [](const clock::time_point t0) { return std::chrono::duration<double, std::micro>(clock::now() - t0).count(); };
    int n_timed = 0;
    for (const qwen4exp_pattern & p : qwen4exp_patterns) {
        if (name != nullptr && strstr(p.name, name) == nullptr) {
            continue;
        }
        for (const int64_t n : { 1, 2, 3, 4, 5 }) {
            ggml_backend_sched_ptr sched(ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), nullptr, (int) backends.size(), 1024, false, true));
            graph g = make_graph(p, n, backends[0]);
            for (ggml_tensor * t : g.b->inputs) {
                ggml_set_output(t); // the runs read the same inputs again, so no node may get their memory
                ggml_backend_sched_set_tensor_backend(sched.get(), t, backends[0]); // no upload in each run
            }
            if (!ggml_backend_sched_alloc_graph(sched.get(), g.b->gf)) {
                printf("FAIL %s n=%d: not allocated\n", p.name, (int) n);
                return 1;
            }
            set_inputs(*g.b, 100*n);
            const auto run = [&](const int reps) {
                const auto t0 = clock::now();
                for (int i = 0; i < reps; ++i) {
                    ggml_backend_sched_graph_compute_async(sched.get(), g.b->gf);
                }
                ggml_backend_sched_synchronize(sched.get());
                return us_since(t0)/reps;
            };
            run(4); // the first ones launch single jobs and capture the CUDA graph
            const int reps = std::max(4, (int) (6000.0/run(8)));
            std::vector<double> us;
            for (int i = 0; i < 5; ++i) {
                us.push_back(run(reps));
            }
            std::sort(us.begin(), us.end());
            uint64_t hash = 14695981039346656037ull;
            for (const uint8_t b : get_outputs(*g.b)) {
                hash = (hash ^ b)*1099511628211ull;
            }
            printf("time %-20s rows %d us %9.2f min %9.2f max %9.2f hash %016llx\n", p.name, (int) n, us[2], us.front(), us.back(), (unsigned long long) hash);
            fflush(stdout);
            n_timed++;
        }
    }
    return n_timed > 0 ? 0 : 1;
}

// one line for each output that differs: how many values, and the first 5 of them in hex
static bool print_diff(const char * what, const std::vector<ggml_type> & types, const std::vector<size_t> & sizes, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t pos  = 0;
    bool   same = true;
    for (size_t o = 0; o < sizes.size(); ++o) {
        const size_t ts = types[o] == GGML_TYPE_F16 ? 2 : 4;
        size_t      n_bad = 0;
        std::string first;
        for (size_t i = 0; i < sizes[o]/ts; ++i) {
            uint32_t u = 0, v = 0;
            memcpy(&u, &a[pos + i*ts], ts);
            memcpy(&v, &b[pos + i*ts], ts);
            if (u == v) {
                continue;
            }
            if (n_bad++ < 5) {
                char buf[96];
                float x, y;
                memcpy(&x, &u, 4);
                memcpy(&y, &v, 4);
                snprintf(buf, sizeof(buf), " [%zu] %08x %08x", i, u, v);
                first += buf;
                if (ts == 4 && types[o] == GGML_TYPE_F32) {
                    snprintf(buf, sizeof(buf), " (%.9g %.9g)", x, y);
                    first += buf;
                }
            }
        }
        if (n_bad > 0) {
            printf("  %s: output %zu (%s) %zu of %zu values differ:%s\n", what, o, ggml_type_name(types[o]), n_bad, sizes[o]/ts, first.c_str());
            same = false;
        }
        pos += sizes[o];
    }
    return same;
}

struct dump_file {
    FILE * f;
    dump_file(const char * name, const char * mode) : f(fopen(name, mode)) {}
    ~dump_file() { if (f) { fclose(f); } }
    void put(const void * p, size_t n) const { GGML_ASSERT(fwrite(p, 1, n, f) == n); }
    bool get(void * p, size_t n) const { return fread(p, 1, n, f) == n; }
};

struct seen_values {
    std::string nan;      // the first node with NaN
    float       amax = 0; // the largest input of a quantized matmul, above 2047 the F16 sum of a q8_1 block can overflow
    float       bsum = 0; // the largest sum of 32 such inputs, F16 ends at 65504
};

// Single nodes against single nodes, the whole graph against itself, and both against each other. The results of the whole
// graphs go to a file, so that a run with other joins can be compared.
static int diagnose(const std::vector<ggml_backend_t> & backends, const char * file, const char * name) {
    const dump_file dump(file, "wb");
    GGML_ASSERT(dump.f);
    for (const qwen4exp_pattern & p : qwen4exp_patterns) {
        if (name != nullptr && strstr(p.name, name) == nullptr) {
            continue;
        }
        for (const int64_t n : { 1, 2, 3, 4, 5, 8, 9, 24, 65, 256, 1024 }) {
            if (n > 256 && name == nullptr) {
                continue; // only for one pattern, it takes a while
            }
            std::vector<ggml_type> types;
            std::vector<size_t>    sizes;
            std::vector<uint8_t>   res[6]; // 2 x single, 4 x whole: direct, warmup, capture, replay
            seen_values            seen;
            for (int s = 0; s < 2; ++s) {
                ggml_backend_sched_ptr sched(ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), nullptr, (int) backends.size(), 1024, false, true));
                if (s == 0) {
                    ggml_backend_sched_set_eval_callback(sched.get(), [](ggml_tensor * t, bool ask, void * user) {
                        seen_values & seen = *(seen_values *) user;
                        if (ask) {
                            return true;
                        }
                        const ggml_tensor * x = t->op == GGML_OP_MUL_MAT && ggml_is_quantized(t->src[0]->type) ? t->src[1] : nullptr;
                        std::vector<float> v;
                        if (x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
                            v.resize(ggml_nelements(x));
                            ggml_backend_tensor_get(x, v.data(), 0, ggml_nbytes(x));
                            for (size_t i = 0; i < v.size(); i += 32) {
                                float sum = 0;
                                for (size_t j = i; j < std::min(v.size(), i + 32); ++j) {
                                    seen.amax = std::max(seen.amax, std::fabs(v[j]));
                                    sum += v[j];
                                }
                                seen.bsum = std::max(seen.bsum, std::fabs(sum));
                            }
                        }
                        if (!seen.nan.empty() || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                            return true;
                        }
                        v.resize(ggml_nelements(t));
                        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
                        for (const float f : v) {
                            uint32_t u;
                            memcpy(&u, &f, 4);
                            if ((u & 0x7fffffff) > 0x7f800000) {
                                seen.nan = std::string(ggml_op_desc(t)) + " " + t->name;
                                break;
                            }
                        }
                        return true;
                    }, &seen);
                }
                graph g = make_graph(p, n, backends[0]);
                GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), g.b->gf));
                for (int run = 0; run < (s == 0 ? 2 : 4); ++run) {
                    set_inputs(*g.b, 100*n);
                    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), g.b->gf) == GGML_STATUS_SUCCESS);
                    res[2*s + run] = get_outputs(*g.b);
                }
                if (s == 0) {
                    for (const ggml_tensor * t : g.b->outs) {
                        types.push_back(t->type);
                        sizes.push_back(ggml_nbytes(t));
                    }
                }
            }
            const bool same_single = res[0] == res[1];
            const bool same_whole  = res[2] == res[3] && res[2] == res[4] && res[2] == res[5];
            printf("%s n=%d: single twice %s, whole 4 times %s, whole against single %s, largest input %.0f, sum of 32 %.0f%s%s\n", p.name, (int) n, same_single ? "same" : "DIFFERENT", same_whole ? "same" : "DIFFERENT",
                    res[0] == res[2] ? "same" : "DIFFERENT", seen.amax, seen.bsum, seen.nan.empty() ? "" : ", first NaN in ", seen.nan.c_str());
            print_diff("single against single", types, sizes, res[0], res[1]);
            for (int k = 3; k < 6; ++k) {
                print_diff("whole against whole", types, sizes, res[2], res[k]);
            }
            print_diff("single against whole", types, sizes, res[0], res[2]);
            fflush(stdout);

            char head[64] = {};
            snprintf(head, sizeof(head), "%s n=%d", p.name, (int) n);
            const uint64_t n_outs = sizes.size();
            dump.put(head, sizeof(head));
            dump.put(&n_outs, sizeof(n_outs));
            for (size_t o = 0; o < sizes.size(); ++o) {
                const uint64_t e[2] = { (uint64_t) types[o], sizes[o] };
                dump.put(e, sizeof(e));
            }
            dump.put(res[2].data(), res[2].size());
        }
    }
    return 0;
}

// the whole graphs of two runs of diagnose, for example with and without the joins in ICEPICK_OFF
static int compare_dumps(const char * file_a, const char * file_b) {
    const dump_file fa(file_a, "rb");
    const dump_file fb(file_b, "rb");
    GGML_ASSERT(fa.f && fb.f);
    int n_same = 0, n_bad = 0;
    char head[2][64];
    while (fa.get(head[0], 64) && fb.get(head[1], 64)) {
        GGML_ASSERT(memcmp(head[0], head[1], 64) == 0);
        std::vector<uint8_t>   res[2];
        std::vector<ggml_type> types;
        std::vector<size_t>    sizes;
        for (int s = 0; s < 2; ++s) {
            const dump_file & f = s == 0 ? fa : fb;
            types.clear();
            sizes.clear();
            uint64_t n_outs = 0;
            size_t   total  = 0;
            GGML_ASSERT(f.get(&n_outs, sizeof(n_outs)));
            for (uint64_t o = 0; o < n_outs; ++o) {
                uint64_t e[2];
                GGML_ASSERT(f.get(e, sizeof(e)));
                types.push_back((ggml_type) e[0]);
                sizes.push_back(e[1]);
                total += e[1];
            }
            res[s].resize(total);
            GGML_ASSERT(f.get(res[s].data(), total));
        }
        if (res[0] == res[1]) {
            n_same++;
        } else {
            n_bad++;
            printf("DIFFERENT %s\n", head[0]);
            print_diff("first against second file", types, sizes, res[0], res[1]);
        }
    }
    printf("%d graphs the same in both files, %d different\n", n_same, n_bad);
    return n_bad > 0 || n_same == 0;
}

// what the backend says when a kernel for prompt blocks runs for the first time
static std::string backend_log;

static const std::pair<const char *, const char *> kernel_lines[] = {
    { "gdn_inputs", "(gdn-inputs)" },
    { "layer_q8_0", "prompt-mixer kernels, with the rows for the next matmuls" },
    { "gdn_out",    "prompt-norm-gate kernels, with the rows for the next matmuls" },
    { "attn_out",   "prompt-gated kernels, with the rows for the next matmuls" },
};

// the joins of qwen4-tail.cu that a pattern must have, the backend logs their numbers at its end
static const std::pair<const char *, const char *> join_names[] = {
    { "memory_in", "memory-in" }, { "router", "router-top8" }, { "ffn_tail", "ffn-tail" }, { "index_64", "index-select" }, { "look", "look-in" }, { "look", "look-norm" },
};

// row-groups: in these jobs a token of a step with 5 to 8 tokens gets the bits of a step with 3 tokens.
// Each pattern runs with n tokens, and again with 3 of them at a time.
static int same_rows(const std::vector<ggml_backend_t> & backends, const char * name) {
    const auto compute = [&](const qwen4exp_pattern & p, const int64_t n, const std::vector<std::vector<uint8_t>> * from, const int64_t first, std::vector<std::vector<uint8_t>> * inputs) {
        std::vector<std::vector<uint8_t>> res;
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), nullptr, (int) backends.size(), 1024, false, true));
        graph g = make_graph(p, n, backends[0], n > 3);
        if (!ggml_backend_sched_alloc_graph(sched.get(), g.b->gf)) {
            return res;
        }
        if (from == nullptr) {
            set_inputs(*g.b, 100*n);
        }
        for (size_t i = 0; i < g.b->inputs.size(); ++i) {
            ggml_tensor * t = g.b->inputs[i];
            const size_t nbytes = ggml_nbytes(t);
            if (from != nullptr) {
                const size_t row = nbytes/n;
                if (first*row + nbytes > (*from)[i].size()) {
                    return res;
                }
                ggml_backend_tensor_set(t, (*from)[i].data() + first*row, 0, nbytes);
            } else {
                inputs->emplace_back(nbytes);
                ggml_backend_tensor_get(t, inputs->back().data(), 0, nbytes);
            }
        }
        if (ggml_backend_sched_graph_compute(sched.get(), g.b->gf) != GGML_STATUS_SUCCESS) {
            return res;
        }
        for (ggml_tensor * t : g.b->outs) {
            res.emplace_back(ggml_nbytes(t));
            ggml_backend_tensor_get(t, res.back().data(), 0, res.back().size());
        }
        return res;
    };
    int n_ok = 0, n_fail = 0;
    for (const qwen4exp_pattern & p : qwen4exp_patterns) {
        // The patterns whose inputs and outputs are rows of tokens. Not shared_expert: there cuBLAS computes the share, and its sums depend on the number of tokens.
        // In the model ffn_tail has this matmul in one of its jobs.
        bool listed = false;
        for (const char * s : { "hc_q8_0", "layer_q8_0", "head_q8_0", "gdn_out", "attn_out", "router", "ffn_tail" }) {
            listed = listed || strcmp(p.name, s) == 0;
        }
        if (!listed || (name != nullptr && strstr(p.name, name) == nullptr)) {
            continue;
        }
        for (const int64_t n : { 5, 6, 7, 8 }) {
            std::vector<std::vector<uint8_t>> inputs;
            const auto all = compute(p, n, nullptr, 0, &inputs);
            size_t n_bad = 0, n_values = 0;
            bool   ran   = !all.empty();
            for (int64_t t0 = 0; t0 < n && ran; t0 += 3) {
                const int64_t first = std::min(t0, n - 3);
                const auto part = compute(p, 3, &inputs, first, nullptr);
                ran = part.size() == all.size();
                for (size_t o = 0; o < part.size() && ran; ++o) {
                    const size_t row = part[o].size()/3;
                    ran = all[o].size() == row*n;
                    for (size_t i = 0; i < part[o].size()/4 && ran; ++i) {
                        n_bad += memcmp(&all[o][first*row + 4*i], &part[o][4*i], 4) != 0;
                        n_values++;
                    }
                }
            }
            const bool ok = ran && n_bad == 0;
            printf("%s same-rows %-20s %d tokens: %s, %zu of %zu values differ\n", ok ? "ok  " : "FAIL", p.name, (int) n, ran ? "computed" : "NOT COMPUTED", n_bad, n_values);
            fflush(stdout);
            (ok ? n_ok : n_fail)++;
        }
    }
    printf("same-rows: %d ok, %d failed\n", n_ok, n_fail);
    return n_fail == 0 && n_ok > 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    ggml_log_set([](ggml_log_level, const char * text, void *) {
        backend_log += text;
        fputs(text, stderr);
    }, nullptr);
    if (argc > 3 && strcmp(argv[1], "--compare") == 0) {
        return compare_dumps(argv[2], argv[3]);
    }
    ggml_backend_load_all();
    ggml_backend_ptr gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    std::vector<ggml_backend_t> backends;
    if (gpu) {
        backends.push_back(gpu.get());
    }
    backends.push_back(cpu.get());
    printf("backend: %s\n", ggml_backend_name(backends[0]));
    if (argc > 1 && strcmp(argv[1], "--time") == 0) {
        return time_patterns(backends, argc > 2 ? argv[2] : nullptr);
    }
    if (argc > 1 && strcmp(argv[1], "--same-rows") == 0) {
        return same_rows(backends, argc > 2 ? argv[2] : nullptr);
    }
    if (argc > 2 && strcmp(argv[1], "--diagnose") == 0) {
        return diagnose(backends, argv[2], argc > 3 ? argv[3] : nullptr);
    }

    constexpr int n_runs = 4; // direct, warmup, capture and replay of a CUDA graph

    // NULL on a backend without these joins
    void (*set_tail_off)(bool) = gpu == nullptr ? nullptr :
        (void (*)(bool)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu.get())), "ggml_cuda_qwen4_tail_set_off");
    printf("reference: %s\n", set_tail_off ? "single nodes and the jobs before qwen4-tail.cu" : "single nodes");

    int n_ok = 0, n_fail = 0;
    for (const qwen4exp_pattern & p : qwen4exp_patterns) {
        if (argc > 1 && strstr(p.name, argv[1]) == nullptr) {
            continue;
        }
        // one scheduler for all row counts
        ggml_backend_sched_ptr whole (ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 1024, false, true));
        ggml_backend_sched_ptr before(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 1024, false, true));
        ggml_backend_sched_ptr single(ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 1024, false, true));
        ggml_backend_sched_set_eval_callback(single.get(), [](ggml_tensor *, bool, void *) { return true; }, nullptr);

        // the last ones are prompt blocks. Below 0: batches that check a draft
        for (const int64_t rows : { 3, 1, 2, 3, 4, 5, 8, -8, -4, -5, -6, -7, 9, 24, 25, 32, 37, 65, 128, 3, 129, 200, 255, 300, 256, 1024 }) {
            const int64_t n     = std::abs(rows);
            const bool    draft = rows < 0;
            if (draft && (strcmp(p.name, "router") == 0 || strcmp(p.name, "ffn_tail") == 0)) {
                continue; // without the join cuBLAS computes one of their matmuls, and its sums depend on the number of tokens. See --same-rows
            }
            if (!gpu && n > 256) {
                continue; // slow, and the CPU does not join jobs
            }
            std::vector<std::vector<uint8_t>> res[3];
            size_t       bad      = SIZE_MAX;
            int          bad_run  = 0;
            const char * bad_with = "";
            bool   computed = true;
            graph  g;
            for (int s = 0; s < 3; ++s) {
                if (s == 1 && set_tail_off == nullptr) {
                    continue;
                }
                ggml_backend_sched_t sched = s == 0 ? single.get() : s == 1 ? before.get() : whole.get();
                if (set_tail_off != nullptr) {
                    set_tail_off(s == 1);
                }
                g = make_graph(p, n, backends[0], draft);
                ggml_backend_sched_reset(sched);
                computed = computed && ggml_backend_sched_alloc_graph(sched, g.b->gf);
                for (int run = 0; run < n_runs && computed; ++run) {
                    set_inputs(*g.b, 100*n + run);
                    computed = ggml_backend_sched_graph_compute(sched, g.b->gf) == GGML_STATUS_SUCCESS;
                    res[s].push_back(get_outputs(*g.b));
                }
            }
            for (int s = 0; s < 2; ++s) {
                if (res[s].empty() || (s == 0 && gpu && p.joined_before)) {
                    continue;
                }
                for (int run = 0; run < n_runs && computed && bad == SIZE_MAX; ++run) {
                    const auto & a = res[s][run];
                    const auto & c = res[2][run];
                    const auto diff = std::mismatch(a.begin(), a.end(), c.begin());
                    if (diff.first != a.end()) {
                        bad      = diff.first - a.begin();
                        bad_run  = run;
                        bad_with = s == 0 ? "the single nodes" : "the jobs before qwen4-tail.cu";
                    }
                }
            }
            bool has_nan = false;
            size_t pos = 0;
            for (const ggml_tensor * t : g.b->outs) {
                for (size_t i = 0; computed && t->type == GGML_TYPE_F32 && i < ggml_nbytes(t); i += sizeof(float)) {
                    uint32_t u;
                    memcpy(&u, &res[0][0][pos + i], sizeof(u));
                    has_nan = has_nan || (u & 0x7fffffff) > 0x7f800000;
                }
                pos += ggml_nbytes(t);
            }
            if (!computed) {
                printf("FAIL %s n=%d: not computed\n", p.name, (int) rows);
            }
            if (has_nan) {
                printf("FAIL %s n=%d: the pattern computes NaN, that proves nothing\n", p.name, (int) rows);
            }
            if (bad != SIZE_MAX) {
                printf("FAIL %s n=%d: run %d differs in output %d from %s\n", p.name, (int) rows, bad_run, first_output(*g.b, bad), bad_with);
            }
            const bool ok = computed && !has_nan && bad == SIZE_MAX;
            n_ok   += ok;
            n_fail += !ok;
        }
    }

    // the same bits prove nothing if the jobs were not joined
    char desc[256] = "";
    if (gpu) {
        snprintf(desc, sizeof(desc), "%s", ggml_backend_dev_description(ggml_backend_get_device(gpu.get())));
    }
    const bool ampere_ada = icepick_test_ampere_ada(desc);
    for (const auto & [name, text] : kernel_lines) {
        if ((!ampere_ada && strstr(desc, "RTX 5090") == nullptr) || getenv("ICEPICK_OFF") != nullptr || (argc > 1 && strstr(name, argv[1]) == nullptr)) {
            continue;
        }
        const bool ran = backend_log.find(text) != std::string::npos;
        printf("%s %s: the joined kernel %s\n", ran ? "OK" : "FAIL", name, ran ? "ran" : "did not run");
        n_fail += !ran;
    }

    gpu.reset(); // logs the numbers of the joins
    for (const auto & [pattern, name] : join_names) {
        if ((!ampere_ada && strstr(desc, "RTX 5090") == nullptr) || getenv("ICEPICK_OFF") != nullptr || (argc > 1 && strstr(pattern, argv[1]) == nullptr)) {
            continue;
        }
        long long joined = 0, single = 0;
        const size_t pos = backend_log.find(std::string("icepick: ") + name + " jobs launched or captured: ");
        // with fewer SMs some batches take other kernels for a single node, and a job must not change its sums. So there a part of them stays single
        const bool   ok  = pos != std::string::npos && sscanf(backend_log.c_str() + backend_log.find("captured: ", pos), "captured: %lld joined, %lld single", &joined, &single) == 2 && joined > 0 && (single == 0 || ampere_ada);
        printf("%s %s: %lld joined, %lld single\n", ok ? "OK" : "FAIL", name, joined, single);
        n_fail += !ok;
    }

    printf("%d graphs with the same bits, %d failed\n", n_ok, n_fail);
    return n_fail == 0 && n_ok > 0 ? 0 : 1;
}
