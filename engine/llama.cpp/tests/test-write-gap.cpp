// Writing an answer: the host prepares work while the device computes (ckpt-gpu, follow-ahead, plan-ahead), and sends it at once
// (one-upload).
// The steps are the ones of the server with MTP guesses and copies of known text. On a device with lazy queues, where queued
// work runs as late as possible or in random order, every bit has to be the same as with all of them switched off.

#include "common.h"
#include "lazy-device.h"
#include "tiny-qwen4exp.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../ggml/src/ggml-icepick.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct result {
    std::vector<float> out;
    int64_t n_steps    = 0;
    int64_t n_built    = 0; // graphs of the target that were built while the device had nothing to do
    int64_t max_graphs = 0; // graphs in the queues while a step waits for the target, only without a random order
    int64_t n_host     = 0; // bytes of the states before the copies that came to the host
    int64_t n_back     = 0; // refused copies
};

struct writer {
    static constexpr int n_ctx   = 1536;
    static constexpr int n_batch = 512;
    static constexpr int n_rs    = 4;

    const bool ckpt_gpu = !icepick_off("ckpt-gpu");
    const bool follow   = icepick_on("follow-ahead") && !icepick_off("follow-ahead");

    llama_context_ptr tgt;
    llama_context_ptr mtp;

    result & res;

    llama_pos            pos = 0;
    std::vector<uint8_t> state;

    writer(llama_model * model, result & res) : res(res) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = n_ctx;
        cp.n_batch         = n_batch;
        cp.n_ubatch        = 256;
        cp.n_seq_max       = 1;
        cp.n_rs_seq        = n_rs;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        tgt.reset(llama_init_from_model(model, cp));
        cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = tgt.get();
        cp.n_rs_seq  = 0;
        mtp.reset(llama_init_from_model(model, cp));
    }

    bool init() {
        if (!tgt || !mtp) {
            return false;
        }
        llama_set_embeddings_nextn(tgt.get(), true, /*masked =*/ false);
        llama_set_embeddings_nextn(mtp.get(), true, /*masked =*/ true);
        return llama_set_embeddings_nextn_dev(tgt.get(), true) && llama_set_ctx_state_src(mtp.get(), tgt.get());
    }

    bool decode(llama_context * ctx, llama_pos p, int n, bool draft, bool out) const {
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = batch.add((p + i)*7 % 113 + (p + i) % 11, p + i, 0, out);
            if (draft) {
                batch.set_embd_state_row(idx, i == 0 ? n_batch : i - 1);
            }
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    }

    int64_t n_reused() const {
        return llama_perf_context(tgt.get()).n_reused;
    }

    void logits(llama_context * ctx, int n) {
        for (int i = 0; i < n; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            res.out.insert(res.out.end(), l, l + N_VOC);
        }
    }

    // one batch, of which the first n_keep tokens stay
    bool step(int n, int n_keep, bool replay = false) {
        const bool is_copy = n > n_rs + 1 && !replay;

        const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | (ckpt_gpu ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0);
        if (is_copy) {
            state.assign(llama_state_seq_get_size_ext(tgt.get(), 0, flags), 0);
            if (llama_state_seq_get_data_ext(tgt.get(), state.data(), state.size(), 0, flags) != state.size()) {
                return false;
            }
            res.n_host += state.size();
        }

        const int64_t reused = n_reused();
        if (!decode(tgt.get(), pos, n, false, true)) {
            return false;
        }
        res.n_steps++;
        res.n_built += n_reused() == reused;

        // the order of the server
        if (follow && !decode(mtp.get(), pos, n, true, false)) {
            return false;
        }
        res.max_graphs = std::max(res.max_graphs, (int64_t) lazy::count.n_graphs_queued);

        llama_prepare_next(tgt.get());
        llama_synchronize(tgt.get());
        if (!follow && !decode(mtp.get(), pos, n, true, false)) {
            return false;
        }
        logits(tgt.get(), n);

        if (n_keep < n && is_copy) {
            // the memory cannot take back so many tokens: the state before the copy, then the tokens that stay
            if (llama_state_seq_set_data_ext(tgt.get(), state.data(), state.size(), 0, flags) != state.size()) {
                return false;
            }
            res.n_back++;
            llama_memory_seq_rm(llama_get_memory(tgt.get()), 0, pos, -1);
            llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);
            return step(n_keep, n_keep, true);
        }

        if (!llama_copy_ctx_state_row(mtp.get(), n_keep - 1, n_batch)) {
            return false;
        }
        pos += n_keep;
        if (n_keep < n) {
            if (!llama_memory_seq_rm(llama_get_memory(tgt.get()), 0, pos, -1) || !llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1)) {
                return false;
            }
        }

        // the first guess for the next batch
        if (!decode(mtp.get(), pos, 1, true, true)) {
            return false;
        }
        logits(mtp.get(), 1);
        return llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos, -1);
    }

    bool prompt(int n) {
        std::vector<float> zero(N_EMBD*N_HC, 0.25f);
        for (int i = 0; i < n; i += n_batch) {
            const int n_cur = std::min(n - i, n_batch);
            if (!decode(tgt.get(), pos, n_cur, false, false) ||
                    (i == 0 && !llama_set_embeddings_nextn_rows(tgt.get(), n_batch, 1, zero.data())) ||
                    !decode(mtp.get(), pos, n_cur, true, false) ||
                    !llama_copy_ctx_state_row(mtp.get(), n_cur - 1, n_batch)) {
                return false;
            }
            pos += n_cur;
        }
        return true;
    }
};

static bool write_answers(llama_model * model, result & res) {
    writer w(model, res);
    if (!w.init()) {
        fprintf(stderr, "failed to create the contexts\n");
        return false;
    }

    struct one { int n; int n_keep; };
    // guesses, copies in a row over several borders of 256 cells, refused copies (also right behind a refused guess), guesses again
    const std::vector<one> answer = {
        { 1, 1 }, { 3, 3 }, { 3, 1 }, { 5, 5 }, { 5, 2 }, { 5, 5 }, { 65, 65 }, { 65, 65 }, { 65, 65 }, { 65, 65 }, { 65, 65 }, { 65, 37 },
        { 5, 5 }, { 3, 2 }, { 65, 1 }, { 65, 65 }, { 5, 3 }, { 65, 24 }, { 65, 65 }, { 2, 2 }, { 8, 8 }, { 9, 5 }, { 25, 25 }, { 24, 3 },
        { 3, 3 }, { 65, 65 }, { 65, 65 }, { 65, 65 }, { 5, 5 }, { 5, 1 }, { 1, 1 },
    };

    // a prompt, an answer, a second question behind it, and a new text
    for (const int n_prompt : { 230, 40, -300 }) {
        if (n_prompt < 0) {
            llama_memory_clear(llama_get_memory(w.tgt.get()), true);
            llama_memory_clear(llama_get_memory(w.mtp.get()), true);
            w.pos = 0;
        }
        if (!w.prompt(std::abs(n_prompt))) {
            fprintf(stderr, "failed to read a prompt\n");
            return false;
        }
        for (const auto & s : answer) {
            // the end of the context
            if (w.pos + s.n > writer::n_ctx) {
                break;
            }
            if (!w.step(s.n, s.n_keep)) {
                fprintf(stderr, "a step with %d tokens at position %d failed\n", s.n, w.pos);
                return false;
            }
        }
    }

    // a stop: a batch is queued, then both texts are dropped, and a new one starts
    if (w.pos + 65 <= writer::n_ctx && !w.decode(w.tgt.get(), w.pos, 65, false, true)) {
        return false;
    }
    llama_memory_seq_rm(llama_get_memory(w.tgt.get()), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(w.mtp.get()), 0, -1, -1);
    w.pos = 0;
    return w.prompt(250) && w.step(5, 5) && w.step(65, 10) && w.step(5, 5);
}

// two slots write together, then one ends and the other one goes on alone over the borders of the context window
// a graph for both must not be built from the cells of one
static bool two_slots(llama_model * model, result & res) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1536;
    cp.n_batch         = 512;
    cp.n_ubatch        = 256;
    cp.n_seq_max       = 2;
    cp.n_rs_seq        = 4;
    cp.kv_unified      = true;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        return false;
    }
    llama_pos pos[2] = { 0, 0 };

    const auto step = [&](int n0, int n1, bool out) {
        common_batch batch(ctx.get());
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < (s == 0 ? n0 : n1); ++i, ++pos[s]) {
                batch.add((pos[s]*7 + s*31) % 113 + pos[s] % 11, pos[s], s, out);
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        llama_prepare_next(ctx.get());
        llama_synchronize(ctx.get());
        for (int i = 0; out && i < n0 + n1; ++i) {
            const float * l = llama_get_logits_ith(ctx.get(), i);
            res.out.insert(res.out.end(), l, l + N_VOC);
        }
        return true;
    };

    bool ok = step(120, 0, false) && step(0, 60, false);
    for (int i = 0; i < 4 && ok; ++i) {
        ok = step(3, 3, true) && step(5, 5, true) && step(3, 0, true) && step(0, 3, true) && step(65, 0, true);
    }
    // the second one ends
    ok = ok && llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);
    for (int i = 0; i < 12 && ok; ++i) {
        ok = step(65, 0, true) && step(3, 0, true);
    }
    return ok;
}

// the sampler of the device writes its random number into the graph that runs, also when the row count changes from batch to batch
static bool samplers_on_device(llama_model * model, result & res) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx                 = 1024;
    cp.n_batch               = 256;
    cp.n_ubatch              = 256;
    cp.n_seq_max             = 1;
    cp.n_rs_seq              = 4;
    cp.n_outputs_max_per_seq = 5;
    cp.n_threads             = 1;
    cp.n_threads_batch       = 1;
    llama_context_ptr ctx(llama_init_from_model(model, cp));

    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(7));
    if (!ctx || !llama_set_sampler(ctx.get(), 0, chain.get())) {
        fprintf(stderr, "the sampler does not run on the device\n");
        return false;
    }
    llama_pos pos = 0;
    for (int n : { 200, 3, 5, 3, 3, 5, 5, 3, 1, 3, 5, 1, 1, 5, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 3, 1, 5, 3 }) {
        const bool out = n < 100;
        common_batch batch(ctx.get());
        for (int i = 0; i < n; ++i, ++pos) {
            batch.add(pos*7 % 113 + pos % 11, pos, 0, out);
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        llama_prepare_next(ctx.get());
        llama_synchronize(ctx.get());
        for (int i = 0; out && i < n; ++i) {
            const llama_token id = llama_get_sampled_token_ith(ctx.get(), i);
            res.out.push_back((float) id);
            llama_sampler_accept(chain.get(), id);
        }
    }
    llama_set_sampler(ctx.get(), 0, nullptr);
    return true;
}

// too little memory on the device: the state is not saved there, and nothing else changes
static bool no_memory_left(llama_model * model) {
    result res;
    writer w(model, res);
    if (!w.init() || !w.prompt(100) || !w.step(5, 5)) {
        return false;
    }
    const auto save = [&](llama_state_seq_flags flags) {
        flags |= LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        w.state.assign(llama_state_seq_get_size_ext(w.tgt.get(), 0, flags), 0);
        return llama_state_seq_get_data_ext(w.tgt.get(), w.state.data(), w.state.size(), 0, flags) == w.state.size();
    };
    const size_t memory_free = lazy::memory_free;
    lazy::memory_free = 200*1024*1024;
    const bool full = save(LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    lazy::memory_free = memory_free;
    if (full) {
        fprintf(stderr, "the state took the last memory of the device\n");
        return false;
    }
    return save(0) && save(LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && w.step(65, 10) && w.step(5, 5);
}

static int child(const char * file, int seed) {
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_WARN) { fputs(text, stderr); } }, nullptr);
    ggml_backend_load_all();
    ggml_backend_register(&lazy::reg);
    lazy::random_order = seed > 0;
    lazy::rng.seed(seed);

    result res;
    {
        gguf_context_ptr meta = model_meta();
        llama_model_params mp = llama_model_default_params();
        ggml_backend_dev_t devs[] = { &lazy::device, nullptr };
        mp.devices      = devs;
        mp.n_gpu_layers = 99;
        mp.load_mtp     = true;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
        if (!model || !write_answers(model.get(), res) || !two_slots(model.get(), res) || !samplers_on_device(model.get(), res) || !no_memory_left(model.get())) {
            return 1;
        }
    }
    for (size_t i = 0; i < res.out.size(); ++i) {
        if (!std::isfinite(res.out[i])) {
            fprintf(stderr, "value %zu of %zu is not finite\n", i, res.out.size());
            return 1;
        }
    }
    FILE * f = fopen(file, "wb");
    if (!f) {
        return 1;
    }
    const int64_t head[6] = { res.n_steps, res.n_built, res.max_graphs, res.n_host, res.n_back, (int64_t) res.out.size() };
    const bool ok = fwrite(head, sizeof(head), 1, f) == 1 && fwrite(res.out.data(), sizeof(float), res.out.size(), f) == res.out.size();
    fclose(f);
    return ok ? 0 : 1;
}

static bool load(const std::string & file, result & res) {
    FILE * f = fopen(file.c_str(), "rb");
    int64_t head[6];
    if (!f || fread(head, sizeof(head), 1, f) != 1) {
        return false;
    }
    res.n_steps = head[0]; res.n_built = head[1]; res.max_graphs = head[2]; res.n_host = head[3]; res.n_back = head[4];
    res.out.resize(head[5]);
    const bool ok = fread(res.out.data(), sizeof(float), res.out.size(), f) == res.out.size();
    fclose(f);
    remove(file.c_str());
    return ok;
}

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "child") == 0) {
        return child(argv[2], atoi(argv[3]));
    }

    // the switches are read once per process
    struct { const char * name; const char * off; int seed; } runs[] = {
        { "all off",         "ckpt-gpu,follow-ahead,plan-ahead,one-upload", 0 },
        { "all on, late",    "",                                 0 },
        { "random order 1",  "",                                 1 },
        { "random order 2",  "",                                 2 },
        { "random order 3",  "",                                 3 },
        { "only ckpt-gpu",   "follow-ahead,plan-ahead,one-upload", 4 },
        { "only follow",     "ckpt-gpu,plan-ahead,one-upload",   0 },
        { "only plan-ahead", "ckpt-gpu,follow-ahead,one-upload", 0 }, // in a random order the results can be there at once
        { "only one-upload", "ckpt-gpu,follow-ahead,plan-ahead", 7 },
        { "no kept graphs",  "ckpt-gpu,follow-ahead,plan-ahead,one-upload,row-plans", 0 },
    };
    const int n_runs = sizeof(runs)/sizeof(runs[0]);

    std::string all;
    std::vector<std::string> files;
    for (int i = 0; i < n_runs; ++i) {
        files.push_back("test-write-gap-" + std::to_string(i) + "-" + std::to_string((unsigned long) time(nullptr)) + ".bin");
        all += "ICEPICK_ON=follow-ahead ICEPICK_OFF=" + std::string(runs[i].off) + " '" + argv[0] + "' child " + files[i] + " " + std::to_string(runs[i].seed) + " & ";
    }
    if (system((all + "wait").c_str()) != 0) {
        fprintf(stderr, "failed to start the runs\n");
        return 1;
    }

    int n_fail = 0;
    std::vector<result> res(n_runs);
    for (int i = 0; i < n_runs; ++i) {
        if (!load(files[i], res[i])) {
            printf("%-16s FAILED to run\n", runs[i].name);
            n_fail++;
            continue;
        }
        size_t n_diff = res[i].out.size() != res[0].out.size();
        for (size_t k = 0; !n_diff && k < res[0].out.size(); ++k) {
            n_diff += memcmp(&res[i].out[k], &res[0].out[k], sizeof(float)) != 0;
        }
        printf("%-16s %3d steps, %3d graphs built before a launch, up to %d graphs queued, %2d copies refused, %8.1f KiB of state on the host, %zu values: %s\n",
                runs[i].name, (int) res[i].n_steps, (int) res[i].n_built, (int) res[i].max_graphs, (int) res[i].n_back, res[i].n_host/1024.0,
                res[i].out.size(), n_diff == 0 ? "same bits" : "DIFFERENT");
        n_fail += n_diff != 0;
    }
    if (n_fail == 0) {
        const auto check = [&](bool ok, const char * what) {
            if (!ok) {
                printf("FAILED: %s\n", what);
                n_fail++;
            }
        };
        check(res[0].n_back > 0,                                            "no copy was refused");
        check(res[1].n_host < res[0].n_host/10 && res[5].n_host < res[0].n_host/10, "the state before a copy comes to the host");
        check(res[1].max_graphs > res[0].max_graphs && res[6].max_graphs > res[0].max_graphs, "the guesser is not queued behind the target");
        check(res[1].n_built < res[0].n_built && res[7].n_built < res[0].n_built,   "no graph was built ahead");
    }
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
