// The MTP context reads the prompt and the verified tokens without outputs. Later drafts need only the K, V and index
// keys of these rows, so the graph must not select blocks, attend or run the experts for them, and the drafts and the
// cache must be the same bits as if it did.
//
//   test-mtp-no-output [file]   also writes the drafts and the caches to a file, to compare two builds

#include "common.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static constexpr int N_EMBD = 256;
static constexpr int N_HC   = 4;
static constexpr int N_VOC  = 128;
static constexpr int N_H    = N_EMBD*N_HC;
static constexpr int N_UB   = 64;

// ratio: block size of the selection, 0 for dense attention
static gguf_context_ptr model_meta(int32_t ratio) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * g = meta.get();
    const auto key = [](const char * k) { return std::string("qwen4exp.") + k; };
    const auto u32 = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, key(k).c_str(), v); };
    const auto arr = [&](const char * k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(g, key(k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    };

    gguf_set_val_str(g, "general.architecture", "qwen4exp");
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    u32("vocab_size",                        N_VOC);
    u32("context_length",                    4096);
    u32("embedding_length",                  N_EMBD);
    u32("block_count",                       3); // linear attention, full attention, MTP
    u32("nextn_predict_layers",              1);
    u32("feed_forward_length",               384);
    u32("expert_feed_forward_length",        384);
    u32("expert_shared_feed_forward_length", 192);
    u32("expert_count",                      4);
    u32("expert_used_count",                 2);
    u32("attention.head_count",              4);
    u32("attention.head_count_kv",           2);
    u32("attention.key_length",              128);
    u32("attention.value_length",            128);
    u32("attention.indexer.head_count",      4);
    u32("attention.indexer.key_length",      128);
    u32("attention.indexer.top_k",           16);
    u32("hyper_connection.count",            N_HC);
    u32("hyper_connection.low_rank",         8);
    u32("rope.dimension_count",              128);
    u32("ssm.inner_size",                    256);
    u32("ssm.conv_kernel",                   4);
    u32("ssm.state_size",                    128);
    u32("ssm.time_step_rank",                2);
    u32("ssm.group_count",                   2);
    arr("attention.recurrent_layers",        { 1, 0, 0 });
    arr("attention.compress_ratios",         { 0, ratio, ratio });
    arr("rope.dimension_sections",           { 32, 16, 16, 0 });
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    return meta;
}

static void set_tensor_data(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(gen);
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

// the nodes that only the outputs need
static bool count_output_nodes(ggml_tensor * t, bool ask, void * user_data) {
    if (ask && ggml_nelements(t) > 0) {
        switch (t->op) {
            case GGML_OP_LIGHTNING_INDEXER:
            case GGML_OP_TOP_K:
            case GGML_OP_FLASH_ATTN_EXT:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_MUL_MAT_ID:
                ++*(int *) user_data;
                break;
            default:
                break;
        }
    }
    return false;
}

struct options {
    const char * name;
    int32_t      ratio;
    bool         fa;
    ggml_type    type_kv;
    int          n_seq;
};

struct step {
    int  n;                   // tokens per sequence
    std::vector<int> outputs; // rows of a sequence with an output, { -1 } for all
    int  n_keep;              // tokens of the step that stay in the cache
};

struct run_result {
    std::vector<float>   out;   // logits and hidden rows of the rows with outputs, in the order of the steps
    std::vector<uint8_t> state; // the caches after some of the steps
    bool ok = true;
};

// full: all rows of the steps without outputs get one, so that nothing can be left out. these outputs are not recorded
static run_result run(llama_model * model, const options & o, const std::vector<step> & steps, bool full, bool check_nodes) {
    int n_nodes = 0;

    llama_context_params cp = llama_context_default_params();
    cp.ctx_type          = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_ctx             = 4096;
    cp.n_batch           = 1024;
    cp.n_ubatch          = N_UB;
    cp.n_seq_max         = o.n_seq;
    cp.kv_unified        = true;
    cp.n_threads         = 2;
    cp.n_threads_batch   = 2;
    cp.type_k            = o.type_kv;
    cp.type_v            = o.type_kv;
    cp.flash_attn_type   = o.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval           = count_output_nodes;
    cp.cb_eval_user_data = &n_nodes;

    run_result res;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        res.ok = false;
        return res;
    }
    llama_set_embeddings_nextn(ctx.get(), true, /*masked =*/ true);

    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h((size_t) 97*N_H);
    for (float & v : h) {
        v = dist(gen);
    }

    llama_pos pos = 0;
    for (size_t is = 0; is < steps.size(); ++is) {
        const step & st = steps[is];

        const auto has_output = [&](int i) {
            for (const int r : st.outputs) {
                if (r == -1 || r == i) {
                    return true;
                }
            }
            return false;
        };

        common_batch batch(ctx.get());
        std::vector<int32_t> rows;
        for (int s = 0; s < o.n_seq; ++s) {
            for (int i = 0; i < st.n; ++i) {
                const bool    output = has_output(i);
                const int32_t idx    = batch.add((pos + i)*(7 + 4*s) % N_VOC, pos + i, s, output || (full && st.outputs.empty()));
                batch.set_embd_state(idx, { h.data() + (size_t) ((pos + i + 31*s + is) % 97)*N_H, 1, (size_t) N_H });
                if (output) {
                    rows.push_back(idx);
                }
            }
        }

        n_nodes = 0;
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "failed to decode step %zu\n", is);
            res.ok = false;
            return res;
        }
        for (const int32_t idx : rows) {
            const float * logits = llama_get_logits_ith(ctx.get(), idx);
            const float * h_next = llama_get_embeddings_nextn_ith(ctx.get(), idx);
            res.out.insert(res.out.end(), logits, logits + N_VOC);
            res.out.insert(res.out.end(), h_next, h_next + N_H);
        }
        llama_synchronize(ctx.get());

        if (check_nodes && (full || !rows.empty()) != (n_nodes > 0)) {
            fprintf(stderr, "step %zu: %d tokens with %zu outputs computed %d nodes that only outputs need\n", is, st.n, rows.size(), n_nodes);
            res.ok = false;
        }

        // the cache before the rollback, a rollback only drops cells
        for (int s = 0; s < o.n_seq && (st.n > 1 || is + 1 == steps.size()); ++s) {
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), s));
            if (llama_state_seq_get_data(ctx.get(), state.data(), state.size(), s) != state.size()) {
                fprintf(stderr, "failed to read the cache\n");
                res.ok = false;
                return res;
            }
            res.state.insert(res.state.end(), state.begin(), state.end());
        }

        pos += st.n_keep;
        if (st.n_keep < st.n) {
            for (int s = 0; s < o.n_seq; ++s) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), s, pos, -1)) {
                    fprintf(stderr, "failed to roll back\n");
                    res.ok = false;
                    return res;
                }
            }
        }
    }
    return res;
}

static bool same(const run_result & a, const run_result & b) {
    return a.out.size() == b.out.size() && std::memcmp(a.out.data(), b.out.data(), a.out.size()*sizeof(float)) == 0 && a.state == b.state;
}

int main(int argc, char ** argv) {
#ifndef _WIN32
    // abort when a graph does not fit the allocation of the reserved one: a graph without outputs must keep its nodes
    setenv("GGML_SCHED_DEBUG_REALLOC", "2", 1);
#endif
    common_init();
    llama_backend_init();

    FILE * file = argc > 1 ? fopen(argv[1], "wb") : nullptr;
    if (argc > 1 && !file) {
        fprintf(stderr, "failed to open %s\n", argv[1]);
        return 1;
    }

    // as draft-mtp: the prompt over several ubatches, then drafts of one row each and the verified rows without outputs
    std::vector<step> steps = {
        { 150, {}, 150 },
        {   1, { -1 },   1 },
        {   1, { -1 },   1 },
    };
    for (const int n : { 1, 3, 5, 3, 9, 1, 2 }) {
        steps.push_back({ n, {},     n });
        steps.push_back({ 1, { -1 }, 0 }); // the draft is refused
        steps.push_back({ 1, { -1 }, 1 });
        steps.push_back({ 1, { -1 }, 1 });
    }
    // a second prompt, and only some rows of it stay
    steps.push_back({ 200, {},     77 });
    steps.push_back({   1, { -1 }, 1 });
    // outputs of a part of the rows: the last one, one in the middle, the first one, several in different ubatches, all
    for (const auto & outputs : std::vector<std::vector<int>>{ { 99 }, { 40 }, { 0 }, { 3, 17, 70, 71, 98 }, { -1 } }) {
        steps.push_back({ 100, outputs, 30 });
        steps.push_back({   1, { -1 },  1 });
    }
    for (const auto & outputs : std::vector<std::vector<int>>{ { 1 }, { 0, 2 }, { -1 } }) {
        steps.push_back({ 5, outputs, 4 });
        steps.push_back({ 1, { -1 },  1 });
    }

    const options configs[] = {
        { "blocks",                 4, true,  GGML_TYPE_F16, 1 },
        { "blocks, f32 cache",      4, true,  GGML_TYPE_F32, 1 },
        { "blocks, no flash attn",  4, false, GGML_TYPE_F16, 1 },
        { "blocks, 3 sequences",    4, true,  GGML_TYPE_F16, 3 },
        { "dense",                  0, true,  GGML_TYPE_F16, 1 },
        { "dense, no flash attn",   0, false, GGML_TYPE_F16, 2 },
    };

    bool ok = true;
    for (const auto & o : configs) {
        gguf_context_ptr meta = model_meta(o.ratio);
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t cpu[] = { nullptr };
        mp.devices  = cpu;
        mp.load_mtp = true;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
        if (!model) {
            fprintf(stderr, "failed to create the model\n");
            return 1;
        }

        const run_result res = run(model.get(), o, steps, false, file == nullptr);
        const run_result ref = run(model.get(), o, steps, true,  file == nullptr);

        const bool equal = same(res, ref);
        const bool good  = res.ok && ref.ok && equal;
        printf("%-24s %8zu values, %9zu cache bytes: %s\n", o.name, res.out.size(), res.state.size(),
                good ? "OK" : equal ? "FAIL" : "FAIL, different bits");
        ok = ok && good;

        if (file) {
            fwrite(res.out.data(),   sizeof(float), res.out.size(),   file);
            fwrite(res.state.data(), 1,             res.state.size(), file);
        }
    }

    if (file) {
        fclose(file);
    }
    llama_backend_free();
    return ok ? 0 : 1;
}
