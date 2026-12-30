// draft-plans: a DFlash-2 draft model takes turns between two graphs, it reads the features of the kept words and it writes a block of words.
// Both must stay built when both batches have the same number of rows, and the results must not change a bit.
// The switches are read once per process, so the test starts itself with other values of ICEPICK_OFF. Tiny random models on the CPU.
#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

static constexpr int N_EMBD = 64, N_VOC = 160, N_LAYER = 3, N_ROWS = 8, N_STEPS = 24, KERNEL = 2, GROUP = 4, RANK = 8;

static bool write_model(const std::string & path, bool draft) {
    ggml_context_ptr ctx(ggml_init({ 16u << 20, nullptr, false }));
    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * g = meta.get();
    const std::string arch = draft ? "dflash" : "llama";
    const auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, (arch + "." + k).c_str(), v); };
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    u32("vocab_size",              N_VOC);
    u32("context_length",          512);
    u32("embedding_length",        N_EMBD);
    u32("block_count",             N_LAYER);
    u32("feed_forward_length",     96);
    u32("attention.head_count",    4);
    u32("attention.head_count_kv", 2);
    u32("attention.key_length",    16);
    u32("attention.value_length",  16);
    u32("rope.dimension_count",    16);
    gguf_set_val_f32(g, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    if (draft) {
        u32("block_size",       16);
        u32("conv_kernel_size", KERNEL);
        u32("conv_group_size",  GROUP);
        u32("selector_rank",    RANK);
        u32("selector_top_k",   4);
        gguf_set_val_bool(g, "dflash.attention.causal", false);
        const int32_t layers[N_LAYER] = { 0, 1, 2 };
        gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, layers, N_LAYER);
    }
    std::mt19937 rng(draft ? 2 : 1);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    const auto add = [&](const std::string & name, std::vector<int64_t> ne, float mean = 0.0f) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = mean + dist(rng);
        }
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight",  { N_EMBD, N_VOC });
    add("output.weight",      { N_EMBD, N_VOC });
    add("output_norm.weight", { N_EMBD }, 1.0f);
    if (draft) {
        add("fc.weight",              { N_EMBD*N_LAYER, N_EMBD });
        add("enc.output_norm.weight", { N_EMBD }, 1.0f);
        add("selector_predecessor.weight", { RANK, N_VOC });
        add("selector_successor.weight",   { RANK, N_VOC });
        add("selector_hidden.weight",      { N_EMBD, RANK });
    }
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        add(b + "attn_norm.weight",   { N_EMBD }, 1.0f);
        add(b + "ffn_norm.weight",    { N_EMBD }, 1.0f);
        add(b + "attn_q.weight",      { N_EMBD, 64 });
        add(b + "attn_k.weight",      { N_EMBD, 32 });
        add(b + "attn_v.weight",      { N_EMBD, 32 });
        add(b + "attn_output.weight", { 64, N_EMBD });
        if (draft) {
            add(b + "attn_q_norm.weight", { 16 }, 1.0f);
            add(b + "attn_k_norm.weight", { 16 }, 1.0f);
            for (const char * side : { "attn", "ffn" }) {
                add(b + side + "_conv_base",        { N_EMBD, KERNEL, 2 });
                add(b + side + "_conv_proj.weight", { N_EMBD, 2*KERNEL*N_EMBD/GROUP });
            }
        }
        add(b + "ffn_gate.weight",    { N_EMBD, 96 });
        add(b + "ffn_up.weight",      { N_EMBD, 96 });
        add(b + "ffn_down.weight",    { 96, N_EMBD });
    }
    return gguf_write_to_file(g, path.c_str(), false);
}

static llama_model * load(bool draft) {
    const std::string path = (std::filesystem::temp_directory_path() / ("draft-plans-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    if (!write_model(path, draft)) {
        return nullptr;
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices = cpu;
    llama_model * res = llama_model_load_from_file(path.c_str(), mp);
    std::filesystem::remove(path);
    return res;
}

// the steps of a DFlash driver that keeps all words of each block: writes the number of graphs that were used again and all scores to stdout
static bool run() {
    llama_model_ptr tgt(load(false)), dft(load(true));
    CHECK(tgt && dft);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = false;
    llama_context_ptr ctx_tgt(llama_init_from_model(tgt.get(), cp));
    CHECK(ctx_tgt);
    for (int il = 0; il < N_LAYER; ++il) {
        llama_set_embeddings_layer_inp(ctx_tgt.get(), il, true);
    }
    llama_set_embeddings_layer_inp_dev(ctx_tgt.get(), true);
    cp.ctx_other = ctx_tgt.get();
    llama_context_ptr ctx(llama_init_from_model(dft.get(), cp));
    CHECK(ctx);
    llama_set_embeddings_nextn(ctx.get(), true, false); // the candidates and scores of the block
    llama_set_causal_attn(ctx.get(), false);

    common_batch words(ctx_tgt.get()), features(ctx.get()), block(ctx.get());
    int n_before = 0;
    std::vector<float> scores;
    for (int step = 0; step < N_STEPS; ++step) {
        const int pos = step*N_ROWS;
        words.clear();
        features.clear();
        block.clear();
        for (int i = 0; i < N_ROWS; ++i) {
            words.add((pos*31 + i*7 + 3) % N_VOC, pos + i, 0, true);
        }
        CHECK(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, words.get()) == 0);
        CHECK(llama_supports_embd_row(ctx.get()));
        for (int i = 0; i < N_ROWS; ++i) {
            const llama_pos p[4] = { pos + i, pos + i, pos + i, 0 };
            features.add_embd_row(i, p, 0, false);
            block.add(i == 0 ? step % N_VOC : 5, pos + N_ROWS + i, 0, false);
        }
        CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, features.get()) == 0);
        CHECK(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, block.get()) == 0);
        const float * table = llama_get_embeddings_nextn(ctx.get());
        CHECK(table);
        scores.insert(scores.end(), table, table + N_ROWS*N_EMBD);
        CHECK(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos + N_ROWS, -1));
        if (step == N_STEPS/2 - 1) {
            n_before = llama_perf_context(ctx.get()).n_reused;
        }
    }
    const int n_reused = llama_perf_context(ctx.get()).n_reused - n_before;
    fwrite(&n_reused, sizeof(n_reused), 1, stdout);
    fwrite(scores.data(), sizeof(float), scores.size(), stdout);
    return true;
}

static bool run_with(const std::string & self, const std::string & off, int & n_reused, std::string & scores) {
    FILE * f = popen(("ICEPICK_OFF=" + off + " '" + self + "' run").c_str(), "r");
    CHECK(f);
    std::string got;
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0; ) {
        got.append(buf, n);
    }
    CHECK(pclose(f) == 0);
    CHECK(got.size() == sizeof(int) + sizeof(float)*N_STEPS*N_ROWS*N_EMBD);
    memcpy(&n_reused, got.data(), sizeof(int));
    scores = got.substr(sizeof(int));
    return true;
}

int main(int argc, char ** argv) {
    llama_backend_init();
    if (argc > 1 && strcmp(argv[1], "run") == 0) {
        llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }, nullptr);
        return run() ? 0 : 1;
    }
    int n_on = 0, n_off = 0;
    std::string on, off;
    if (!run_with(argv[0], "none", n_on, on) || !run_with(argv[0], "draft-plans", n_off, off)) {
        return 1;
    }
    printf("graphs used again in %d steps: %d of %d, without draft-plans %d; the scores are %s\n", N_STEPS/2, n_on, N_STEPS, n_off, on == off ? "the same" : "DIFFERENT");
    return on == off && n_on == N_STEPS && n_off < n_on ? 0 : 1;
}
