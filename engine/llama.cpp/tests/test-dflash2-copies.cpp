// The draft pass of DFlash-2 with fewer copies: the same candidates and scores bit for bit, and fewer jobs.
//
//   test-dflash2-copies                                              tiny models on the CPU: kernel sizes 1 to 4, blocks of 1 to 16, 1 to 3 sequences
//   test-dflash2-copies bench <target> <draft> <out> <passes> <rows>...   the draft pass alone with real files: times, and a hash of all candidates and scores
//
// The switches are read once per process, so the test starts itself with other values of ICEPICK_OFF.

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

static constexpr int N_EMBD = 64, N_VOC = 160, N_LAYER = 2, N_TARGET = 3, TOP_K = 4, RANK = 8, GROUP = 4, N_BLOCK = 16, N_SEQ = 3, N_CTX = 6;

static std::string self;

static bool write_model(const std::string & path, int kernel) {
    ggml_init_params ip = { 16u << 20, nullptr, false };
    ggml_context_ptr ctx(ggml_init(ip));
    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * g = meta.get();

    const auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, (std::string("dflash.") + k).c_str(), v); };
    gguf_set_val_str(g, "general.architecture", "dflash");
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    u32("vocab_size",              N_VOC);
    u32("context_length",          256);
    u32("embedding_length",        N_EMBD);
    u32("block_count",             N_LAYER);
    u32("feed_forward_length",     96);
    u32("attention.head_count",    4);
    u32("attention.head_count_kv", 2);
    u32("attention.key_length",    16);
    u32("attention.value_length",  16);
    u32("block_size",              N_BLOCK);
    u32("conv_kernel_size",        kernel);
    u32("conv_group_size",         GROUP);
    u32("selector_rank",           RANK);
    u32("selector_top_k",          TOP_K);
    gguf_set_val_f32(g, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(g, "dflash.rope.freq_base", 10000.0f);
    gguf_set_val_bool(g, "dflash.attention.causal", false);
    if (kernel % 2 == 0) { // all layers see a window, as in Muse Glimmer 1.5
        const bool window[N_LAYER] = { true, true };
        u32("attention.sliding_window", 64);
        gguf_set_arr_data(g, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, window, N_LAYER);
    }
    if (kernel == 3) { // the scores go through a soft limit at the end
        gguf_set_val_f32 (g, "dflash.final_logit_softcapping", 20.0f);
        gguf_set_val_bool(g, "dflash.selector_softcap_after_correction", true);
    }
    const int32_t layers[N_TARGET] = { 0, 1, 2 };
    gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, layers, N_TARGET);

    std::mt19937 rng(kernel);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    const auto add = [&](const std::string & name, std::vector<int64_t> ne, float mean = 0.0f) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = mean + dist(rng);
        }
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight",           { N_EMBD, N_VOC });
    add("output.weight",               { N_EMBD, N_VOC });
    add("output_norm.weight",          { N_EMBD }, 1.0f);
    add("fc.weight",                   { N_EMBD*N_TARGET, N_EMBD });
    add("enc.output_norm.weight",      { N_EMBD }, 1.0f);
    add("selector_predecessor.weight", { RANK, N_VOC });
    add("selector_successor.weight",   { RANK, N_VOC });
    add("selector_hidden.weight",      { N_EMBD, RANK });
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "attn_norm.weight",   { N_EMBD }, 1.0f);
        add(b + "ffn_norm.weight",    { N_EMBD }, 1.0f);
        add(b + "attn_q.weight",      { N_EMBD, 64 });
        add(b + "attn_k.weight",      { N_EMBD, 32 });
        add(b + "attn_v.weight",      { N_EMBD, 32 });
        add(b + "attn_output.weight", { 64, N_EMBD });
        add(b + "attn_q_norm.weight", { 16 }, 1.0f);
        add(b + "attn_k_norm.weight", { 16 }, 1.0f);
        add(b + "ffn_gate.weight",    { N_EMBD, 96 });
        add(b + "ffn_up.weight",      { N_EMBD, 96 });
        add(b + "ffn_down.weight",    { 96, N_EMBD });
        for (const char * side : { "attn", "ffn" }) {
            add(b + side + "_conv_base",        { N_EMBD, kernel, 2 });
            add(b + side + "_conv_proj.weight", { N_EMBD, 2*kernel*N_EMBD/GROUP });
        }
    }
    return gguf_write_to_file(g, path.c_str(), false);
}

// counts what a backend computes, views and reshapes are no jobs
static bool count_jobs(ggml_tensor * t, bool ask, void * user_data) {
    if (ask && t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE) {
        ++*(int *) user_data;
    }
    return !ask;
}

// one draft pass for n_seq blocks of n_rows tokens that start at pos
static bool draft_pass(llama_context * ctx, common_batch & batch, int n_seq, int n_rows, llama_pos pos, llama_token first, llama_token mask) {
    batch.clear();
    for (int s = 0; s < n_seq; ++s) {
        for (int i = 0; i < n_rows; ++i) {
            batch.add(i == 0 ? first + s : mask, pos + i, s, false);
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// writes the number of jobs and the table of every shape to stdout
static bool run() {
    for (int kernel = 1; kernel <= 4; ++kernel) {
        const std::string path = (std::filesystem::temp_directory_path() / ("dflash2-copies-" + std::to_string(std::random_device{}()) + ".gguf")).string();
        CHECK(write_model(path, kernel));
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t cpu[] = { nullptr };
        mp.devices = cpu;
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
        std::filesystem::remove(path);
        CHECK(model);

        int jobs = 0;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx             = 256*N_SEQ;
        cp.n_batch           = 128;
        cp.n_ubatch          = 128;
        cp.n_seq_max         = N_SEQ;
        cp.n_threads         = 2;
        cp.n_threads_batch   = 2;
        cp.kv_unified        = true; // the blocks of all sequences run together
        cp.cb_eval           = count_jobs;
        cp.cb_eval_user_data = &jobs;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        CHECK(ctx);
        llama_set_embeddings_nextn(ctx.get(), true, false);
        llama_set_causal_attn(ctx.get(), false);

        // the values of the big model for the first words of each sequence
        std::mt19937 rng(7);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> rows((size_t) N_SEQ*N_CTX*N_EMBD*N_TARGET);
        for (float & v : rows) {
            v = dist(rng);
        }
        common_batch inject(ctx.get());
        for (int s = 0; s < N_SEQ; ++s) {
            for (int i = 0; i < N_CTX; ++i) {
                const llama_pos pos[4] = { i, i, i, 0 };
                inject.add_embd({ rows.data() + (size_t) (s*N_CTX + i)*N_EMBD*N_TARGET, 1, (size_t) N_EMBD*N_TARGET }, pos, s, false);
            }
        }
        CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, inject.get()) == 0);

        common_batch batch(ctx.get());
        for (int n_rows = 1; n_rows <= N_BLOCK; ++n_rows) {
            for (int n_seq = 1; n_seq <= N_SEQ; ++n_seq) {
                jobs = 0;
                CHECK(draft_pass(ctx.get(), batch, n_seq, n_rows, N_CTX, 11 + n_rows, 5));
                const float * table = llama_get_embeddings_nextn(ctx.get());
                CHECK(table);
                fwrite(&jobs, sizeof(jobs), 1, stdout);
                fwrite(table, sizeof(float), (size_t) n_seq*n_rows*N_EMBD, stdout);
                for (int s = 0; s < n_seq; ++s) {
                    CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), s, N_CTX, -1));
                }
            }
        }
    }
    return true;
}

static bool run_with(const std::string & off, std::string & got) {
    FILE * f = popen(("ICEPICK_OFF=" + off + " " + self + " run").c_str(), "r");
    CHECK(f);
    got.clear();
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0; ) {
        got.append(buf, n);
    }
    CHECK(pclose(f) == 0);
    return true;
}

// the jobs that each change saves
static int saved_copies(int kernel, int n_rows, int /*n_seq*/) {
    const int n_conv = 4*N_LAYER;
    const int n_runs = (n_rows > 1) + (n_rows > 2);
    return n_conv*(1 + std::min(kernel, n_rows)) + 2*n_runs;
}

static int saved_pack(int /*kernel*/, int n_rows, int n_seq) {
    // the rows of several sequences lie apart and are still copied together
    return n_rows == 1 ? 0 : n_rows == 2 ? (n_seq == 1 ? 6 : 2) : (n_seq == 1 ? 12 : 4);
}

static bool test_same() {
    struct variant { const char * off; std::vector<int (*)(int, int, int)> saved; };
    const std::vector<variant> variants = {
        { "draft-copies,draft-pack", {} }, // the first one is the reference
        { "draft-pack",              { saved_copies } },
        { "draft-copies",            { saved_pack } },
        { "",                        { saved_copies, saved_pack } },
    };
    std::string want;
    for (const variant & v : variants) {
        std::string got;
        CHECK(run_with(v.off, got));
        if (want.empty()) {
            want = got;
        }
        CHECK(got.size() == want.size());
        size_t at = 0, n_values = 0;
        int most = 0;
        for (int kernel = 1; kernel <= 4; ++kernel) {
            for (int n_rows = 1; n_rows <= N_BLOCK; ++n_rows) {
                for (int n_seq = 1; n_seq <= N_SEQ; ++n_seq) {
                    int jobs, jobs_want, saved = 0;
                    memcpy(&jobs,      got.data()  + at, sizeof(jobs));
                    memcpy(&jobs_want, want.data() + at, sizeof(jobs));
                    at += sizeof(jobs);
                    for (const auto & f : v.saved) {
                        saved += f(kernel, n_rows, n_seq);
                    }
                    if (jobs_want - jobs != saved) {
                        fprintf(stderr, "off '%s', kernel %d, %d rows, %d sequences: %d jobs, %d without the change, expected %d fewer\n", v.off, kernel, n_rows, n_seq, jobs, jobs_want, saved);
                        return false;
                    }
                    most = std::max(most, saved);
                    const size_t n = (size_t) n_rows*n_seq*N_EMBD;
                    const float * a = (const float *) (got.data() + at);
                    bool any = false;
                    for (size_t i = 0; i < n; ++i) {
                        float x;
                        memcpy(&x, a + i, sizeof(x));
                        CHECK(std::isfinite(x));
                        any = any || x != 0.0f;
                    }
                    CHECK(any == (n_rows > 1)); // a table of zeros would prove nothing
                    if (memcmp(got.data() + at, want.data() + at, n*sizeof(float)) != 0) {
                        fprintf(stderr, "off '%s', kernel %d, %d rows, %d sequences: DIFFERENT candidates or scores\n", v.off, kernel, n_rows, n_seq);
                        return false;
                    }
                    at += n*sizeof(float);
                    n_values += n;
                }
            }
        }
        CHECK(at == got.size());
        printf("off '%s': %zu values the same, up to %d jobs fewer\n", v.off, n_values, most);
    }
    return true;
}

static uint64_t hash(uint64_t h, const void * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ ((const uint8_t *) data)[i])*0x100000001b3ull;
    }
    return h;
}

// The candidates of a word come in any order, on a GPU in another one each time. This hash takes them by their id: the ids, then
// the bits of the score of each pair.
static uint64_t hash_sorted(uint64_t h, const float * table, int n_rows, int n_embd, int top_k) {
    std::vector<int> prev(top_k), order(top_k);
    for (int k = 0; k < top_k; ++k) {
        prev[k] = order[k] = k; // the first word has one predecessor, all its rows are the same
    }
    for (int i = 1; i < n_rows; ++i) {
        const float * row = table + (size_t) i*n_embd;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return row[a] < row[b]; });
        for (int k = 0; k < top_k; ++k) {
            h = hash(h, row + order[k], sizeof(float));
            for (int c = 0; c < top_k; ++c) {
                h = hash(h, row + top_k + prev[k]*top_k + order[c], sizeof(float));
            }
        }
        prev = order;
    }
    return h;
}

// the draft pass of real models on the first device, without anything else in between
static bool bench(int argc, char ** argv) {
    CHECK(argc >= 7);
    const int n_ctx = 512, n_pass = atoi(argv[5]);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model_ptr tgt(llama_model_load_from_file(argv[2], mp)), dft(llama_model_load_from_file(argv[3], mp));
    CHECK(tgt && dft);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 8192;
    cp.n_batch         = 4096;
    cp.n_ubatch        = 1024;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx_tgt(llama_init_from_model(tgt.get(), cp));
    CHECK(ctx_tgt);
    cp.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx(llama_init_from_model(dft.get(), cp));
    CHECK(ctx);
    llama_set_embeddings_nextn(ctx.get(), true, false);
    llama_set_causal_attn(ctx.get(), false);

    // the draft model reads the inputs of some layers of the big model
    const int32_t * ids   = llama_model_target_layer_ids(dft.get());
    const int       n_ids = (int) llama_model_target_layer_ids_n(dft.get());
    const int n_tgt = llama_model_n_embd(tgt.get()), n_dft = llama_model_n_embd(dft.get());
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tgt.get()));
    for (int k = 0; k < n_ids; ++k) {
        llama_set_embeddings_layer_inp(ctx_tgt.get(), ids[k], true);
    }
    common_batch batch(ctx_tgt.get());
    for (int i = 0; i < n_ctx; ++i) {
        batch.add((int) ((i*7919ll + 13) % std::min(n_vocab, 20000)), i, 0, i == n_ctx - 1);
    }
    CHECK(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    std::vector<float> rows((size_t) n_ctx*n_ids*n_tgt);
    for (int k = 0; k < n_ids; ++k) {
        const float * layer = llama_get_embeddings_layer_inp(ctx_tgt.get(), ids[k]);
        CHECK(layer);
        for (int i = 0; i < n_ctx; ++i) {
            memcpy(rows.data() + (size_t) (i*n_ids + k)*n_tgt, layer + (size_t) i*n_tgt, n_tgt*sizeof(float));
        }
    }
    common_batch inject(ctx.get());
    for (int i = 0; i < n_ctx; ++i) {
        const llama_pos pos[4] = { i, i, i, 0 };
        inject.add_embd({ rows.data() + (size_t) i*n_ids*n_tgt, 1, (size_t) n_ids*n_tgt }, pos, 0, false);
    }
    CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, inject.get()) == 0);
    llama_synchronize(ctx.get());

    const llama_token mask = llama_vocab_mask(llama_model_get_vocab(dft.get()));
    const int top_k = llama_model_dflash_selector_top_k(dft.get());
    common_batch noise(ctx.get());
    std::ofstream out(argv[4]);
    for (int a = 6; a < argc; ++a) {
        const int n_rows = atoi(argv[a]);
        uint64_t h = 0xcbf29ce484222325ull;
        std::vector<int64_t> us;
        std::string words;
        for (int p = 0; p < n_pass; ++p) {
            const int64_t t0 = ggml_time_us();
            CHECK(draft_pass(ctx.get(), noise, 1, n_rows, n_ctx, (llama_token) ((p*104729ll + 17) % std::min(n_vocab, 20000)), mask));
            const float * table = llama_get_embeddings_nextn(ctx.get());
            us.push_back(ggml_time_us() - t0);
            CHECK(table);
            h = hash_sorted(h, table, n_rows, n_dft, top_k);
            for (int i = 1, prev = 0; i < n_rows && p < 20; ++i) { // the words that the driver takes without sampling
                const float * row = table + (size_t) i*n_dft, * scores = row + top_k + (size_t) prev*top_k;
                prev = (int) (std::max_element(scores, scores + top_k) - scores);
                CHECK(std::isfinite(scores[prev]));
                words += (words.empty() ? "" : ",") + std::to_string((int) row[prev]);
            }
            CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n_ctx, -1));
        }
        out << "{\"rows\": " << n_rows << ", \"hash\": \"" << std::hex << h << std::dec << "\", \"words\": [" << words << "], \"us\": [";
        for (size_t i = 0; i < us.size(); ++i) {
            out << (i ? "," : "") << us[i];
        }
        out << "]}\n";
        std::sort(us.begin(), us.end());
        printf("%d rows: median %lld us, hash %llx\n", n_rows, (long long) us[us.size()/2], (unsigned long long) h);
    }
    return out.good();
}

int main(int argc, char ** argv) {
    llama_backend_init();
    self = argv[0];
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "run") {
        llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }, nullptr);
        return run() ? 0 : 1;
    }
    if (mode == "bench") {
        ggml_backend_load_all();
        return bench(argc, argv) ? 0 : 1;
    }
    return test_same() ? 0 : 1;
}
