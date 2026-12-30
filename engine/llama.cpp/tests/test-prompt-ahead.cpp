// Prompt blocks are prepared and queued while the device still computes the blocks before them (prompt-ahead).
// A device with lazy queues shows two things without a GPU: every bit of the results is the same as without it, also when
// the queued work runs as late as possible or in random order, and the host does not wait for the graphs any more.

#include "common.h"
#include "lazy-device.h"
#include "tiny-qwen4exp.h"
#include "llama-cpp.h"
#include "llama.h"

#include "../ggml/src/ggml-icepick.h"
#include "../ggml/src/ggml-sched-inputs.h"
#include "../src/llama-context.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static llama_model_ptr model_on(ggml_backend_dev_t dev) {
    gguf_context_ptr meta = model_meta();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { dev, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = 99;
    mp.load_mtp     = true;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
}

struct result {
    std::vector<float> out;
    int     n_blocks        = 0; // prompt blocks of both contexts
    int     n_forced        = 0; // graphs that the host waited for while it read the prompt
    int     max_graphs      = 0;
    int64_t n_staged        = 0;
};

// the server reads a prompt in batches of several blocks, the draft context follows after each batch
static bool read_prompts(llama_model * model, result & res) {
    const int n_block = 256;
    const int n_batch = 2*n_block;
    const int n_long  = 10*n_block; // more blocks than inputs fit on the device at the same time

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 3072;
    cp.n_batch         = n_long;
    cp.n_ubatch        = n_block;
    cp.n_seq_max       = 1;
    cp.n_rs_seq        = 4;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    llama_context_ptr tgt(llama_init_from_model(model, cp));
    cp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = tgt.get();
    cp.n_rs_seq  = 0;
    llama_context_ptr mtp(llama_init_from_model(model, cp));
    if (!tgt || !mtp) {
        fprintf(stderr, "failed to create the contexts\n");
        return false;
    }
    llama_set_embeddings_nextn(tgt.get(), true, /*masked =*/ false);
    llama_set_embeddings_nextn(mtp.get(), true, /*masked =*/ true);
    if (!llama_set_embeddings_nextn_dev(tgt.get(), true) || !llama_set_ctx_state_src(mtp.get(), tgt.get())) {
        fprintf(stderr, "the rows of the target do not stay on the device\n");
        return false;
    }

    std::vector<float> pending(N_EMBD*N_HC, 0.25f);

    const auto decode = [&](llama_context * ctx, llama_pos pos, int n, bool draft, int n_out) {
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) {
            const int32_t idx = batch.add((pos + i)*7 % 113 + (pos + i) % 11, pos + i, 0, i >= n - n_out);
            if (draft) {
                batch.set_embd_state_row(idx, i == 0 ? n_long : i - 1);
            }
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };

    // one batch of the target and the catch-up of the draft context, as in common_speculative_process
    const auto step = [&](llama_pos pos, int n, int n_out) {
        if (!decode(tgt.get(), pos, n, false, n_out) ||
            !llama_set_embeddings_nextn_rows(tgt.get(), n_long, 1, pending.data()) ||
            !decode(mtp.get(), pos, n, true, 0)) {
            return false;
        }
        for (int i = 0; i < n_out; ++i) {
            const float * l = llama_get_logits_ith(tgt.get(), n - n_out + i);
            res.out.insert(res.out.end(), l, l + N_VOC);
        }
        return llama_get_embeddings_nextn_rows(tgt.get(), n - 1, 1, pending.data());
    };

    llama_pos pos = 0;
    // the second prompt follows the first one, as the next turn of a chat. 300 = one block and a rest
    for (const std::vector<int> & prompt : { std::vector<int>{ n_batch, n_batch, 300, 4 }, std::vector<int>{ n_batch, n_block, 7 } }) {
        for (int n : prompt) {
            const int  forced = lazy::count.n_graphs_forced;
            lazy::count.max_graphs = lazy::count.n_graphs_queued;
            if (!step(pos, n, n < n_block ? std::min(n, 3) : 0)) {
                fprintf(stderr, "a batch of %d tokens failed\n", n);
                return false;
            }
            if (n == n_batch) {
                res.n_blocks  += 2*n/n_block;
                res.n_forced  += lazy::count.n_graphs_forced - forced;
                res.max_graphs = std::max(res.max_graphs, lazy::count.max_graphs);
            }
            res.out.insert(res.out.end(), pending.begin(), pending.end());
            pos += n;
        }
        // write some tokens, and take one of them back
        for (int i = 0; i < 3; ++i) {
            if (!step(pos, 1 + i, 1 + i)) {
                return false;
            }
            pos += 1 + i;
        }
        llama_memory_seq_rm(llama_get_memory(tgt.get()), 0, pos - 1, -1);
        llama_memory_seq_rm(llama_get_memory(mtp.get()), 0, pos - 1, -1);
        pos--;
    }

    // a stop in the middle of a prompt: both contexts are cleared while blocks may still be queued
    if (!decode(tgt.get(), pos, n_batch, false, 0)) {
        return false;
    }
    llama_memory_clear(llama_get_memory(tgt.get()), true);
    llama_memory_clear(llama_get_memory(mtp.get()), true);
    if (!step(0, n_long, 0) || !step(n_long, 5, 5)) {
        return false;
    }
    llama_memory_clear(llama_get_memory(tgt.get()), true);
    llama_memory_clear(llama_get_memory(mtp.get()), true);
    if (!step(0, n_batch, 0) || !step(n_batch, 5, 5)) {
        return false;
    }

    // the state of a chat, saved right behind a batch
    if (!decode(tgt.get(), n_batch + 5, n_batch, false, 0)) {
        return false;
    }
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(tgt.get(), 0, 0));
    llama_state_seq_get_data_ext(tgt.get(), state.data(), state.size(), 0, 0);
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t b : state) {
        hash = (hash ^ b)*1099511628211ull;
    }
    for (int i = 0; i < 4; ++i) {
        res.out.push_back((float) ((hash >> (16*i)) & 0xFFFF));
    }

    res.n_staged = ggml_backend_sched_get_n_staged(tgt->get_sched());
    return true;
}

// graphs that grow: the compute buffer is replaced while the graphs before are still queued. Then many graphs with large inputs,
// more than the second buffer holds at the same time, and at the end too large for it, so that it is replaced
static bool growing_graphs() {
    ggml_backend_ptr gpu(ggml_backend_dev_init(&lazy::device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
    ggml_backend_t backends[] = { gpu.get(), cpu.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 64, false, false));
    ggml_backend_sched_set_async_inputs(sched.get(), true);

    // the results go to a buffer that is not one of the scheduler
    const int64_t n_max    = 3 << 20;
    const int     n_graphs = 12;
    ggml_context_ptr ctx_out(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * out = ggml_new_tensor_2d(ctx_out.get(), GGML_TYPE_F32, n_max, n_graphs);
    ggml_backend_buffer_ptr buf_out(ggml_backend_alloc_ctx_tensors_from_buft(ctx_out.get(), lazy::buffer_type()));

    for (int k = 0; k < n_graphs; ++k) {
        const int64_t n = k < 4 ? 1000ll << 2*k : k < 9 ? 1 << 20 : n_max;
        ggml_context_ptr ctx(ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
        ggml_set_input(x);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, ggml_cpy(ctx.get(), ggml_add(ctx.get(), ggml_sqr(ctx.get(), x), x), ggml_view_1d(ctx.get(), out, n, k*out->nb[1])));

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_ahead(sched.get(), !icepick_off("prompt-ahead"));
        ggml_backend_sched_set_tensor_backend(sched.get(), x, cpu.get());
        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return false;
        }
        std::vector<float> data(n);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = (float) (i % 100 + k);
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        if (ggml_backend_sched_graph_compute_async(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    ggml_backend_sched_synchronize(sched.get());
    for (int k = 0; k < n_graphs; ++k) {
        std::vector<float> data(1000);
        ggml_backend_tensor_get(out, data.data(), k*out->nb[1], data.size()*sizeof(float));
        for (size_t i = 0; i < data.size(); ++i) {
            const float v = (float) (i % 100 + k);
            if (data[i] != v*v + v) {
                fprintf(stderr, "graph %d: value %zu is %f\n", k, i, data[i]);
                return false;
            }
        }
    }
    return true;
}

// two schedulers with queues of their own share the compute buffer. One of them replaces it while a graph of the other is queued:
// the device stops the test if the buffer goes away too early
static bool shared_buffer_grows() {
    ggml_backend_ptr gpu[2], cpu[2];
    ggml_backend_t   backends[2][2];
    for (int i = 0; i < 2; ++i) {
        gpu[i].reset(ggml_backend_dev_init(&lazy::device, nullptr));
        cpu[i].reset(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
        backends[i][0] = gpu[i].get();
        backends[i][1] = cpu[i].get();
    }
    ggml_backend_sched_ptr parent(ggml_backend_sched_new(backends[0], nullptr, 2, 64, false, false));
    ggml_backend_sched_set_async_inputs(parent.get(), true);
    ggml_backend_sched_ptr child(ggml_backend_sched_new_child(parent.get(), backends[1], nullptr, 2, 64, false, false));

    ggml_context_ptr ctx_out(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * out[2];
    const int64_t sizes[2] = { 1000, 1 << 20 };
    for (int i = 0; i < 2; ++i) {
        out[i] = ggml_new_tensor_1d(ctx_out.get(), GGML_TYPE_F32, sizes[i]);
    }
    ggml_backend_buffer_ptr buf_out(ggml_backend_alloc_ctx_tensors_from_buft(ctx_out.get(), lazy::buffer_type()));

    ggml_backend_sched_t scheds[2] = { child.get(), parent.get() }; // the small graph of the child stays queued
    std::vector<ggml_context_ptr> ctxs;
    for (int i = 0; i < 2; ++i) {
        ctxs.emplace_back(ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_context * ctx = ctxs.back().get();
        ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, sizes[i]);
        ggml_set_input(x);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_add(ctx, ggml_sqr(ctx, x), x), out[i]));
        ggml_backend_sched_reset(scheds[i]);
        ggml_backend_sched_set_ahead(scheds[i], true);
        ggml_backend_sched_set_tensor_backend(scheds[i], x, cpu[1 - i].get());
        if (!ggml_backend_sched_alloc_graph(scheds[i], gf)) {
            return false;
        }
        std::vector<float> data(sizes[i], 3.0f);
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        if (ggml_backend_sched_graph_compute_async(scheds[i], gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        ggml_backend_sched_synchronize(scheds[i]);
    }
    for (int i = 0; i < 2; ++i) {
        std::vector<float> data(sizes[i]);
        ggml_backend_tensor_get(out[i], data.data(), 0, ggml_nbytes(out[i]));
        for (float v : data) {
            if (v != 12.0f) {
                fprintf(stderr, "a graph in a shared buffer gave %f\n", v);
                return false;
            }
        }
    }
    return true;
}

static int child(const char * file, int seed) {
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_WARN) { fputs(text, stderr); } }, nullptr);
    ggml_backend_load_all();
    ggml_backend_register(&lazy::reg);
    lazy::random_order = seed > 0;
    lazy::rng.seed(seed);

    result res;
    {
        llama_model_ptr model = model_on(&lazy::device);
        if (!model || !growing_graphs() || !shared_buffer_grows() || !read_prompts(model.get(), res)) {
            return 1;
        }
    }
    // NaN equals nothing and infinity hides differences: the comparison needs real numbers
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
    const int64_t head[5] = { res.n_blocks, res.n_forced, res.max_graphs, res.n_staged, (int64_t) res.out.size() };
    const bool ok = fwrite(head, sizeof(head), 1, f) == 1 && fwrite(res.out.data(), sizeof(float), res.out.size(), f) == res.out.size();
    fclose(f);
    return ok ? 0 : 1;
}

static bool load(const std::string & file, result & res) {
    FILE * f = fopen(file.c_str(), "rb");
    int64_t head[5];
    if (!f || fread(head, sizeof(head), 1, f) != 1) {
        return false;
    }
    res.n_blocks = head[0]; res.n_forced = head[1]; res.max_graphs = head[2]; res.n_staged = head[3];
    res.out.resize(head[4]);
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
        { "without",               "prompt-ahead,follow-ahead", 0 },
        { "ahead, late",           "",                        0 },
        { "ahead, random order 1", "",                        1 },
        { "ahead, random order 2", "",                        2 },
        { "ahead, random order 3", "",                        3 },
        { "no input-wait",         "input-wait",              0 },
    };
    const int n_runs = sizeof(runs)/sizeof(runs[0]);

    std::string all;
    std::vector<std::string> files;
    for (int i = 0; i < n_runs; ++i) {
        files.push_back("test-prompt-ahead-" + std::to_string(i) + "-" + std::to_string((unsigned long) time(nullptr)) + ".bin");
        all += "ICEPICK_OFF=" + std::string(runs[i].off) + " '" + argv[0] + "' child " + files[i] + " " + std::to_string(runs[i].seed) + " & ";
    }
    if (system((all + "wait").c_str()) != 0) {
        fprintf(stderr, "failed to start the runs\n");
        return 1;
    }

    int n_fail = 0;
    std::vector<result> res(n_runs);
    for (int i = 0; i < n_runs; ++i) {
        if (!load(files[i], res[i])) {
            printf("%-24s FAILED to run\n", runs[i].name);
            n_fail++;
            continue;
        }
        const bool same = res[i].out.size() == res[0].out.size() && memcmp(res[i].out.data(), res[0].out.data(), res[0].out.size()*sizeof(float)) == 0;
        printf("%-24s %3d blocks, host waited for %3d graphs, up to %d graphs queued, %3d uploads ahead, %zu values: %s\n", runs[i].name,
                res[i].n_blocks, res[i].n_forced, res[i].max_graphs, (int) res[i].n_staged, res[i].out.size(), same ? "same bits" : "DIFFERENT");
        n_fail += !same;
    }
    if (n_fail == 0) {
        // the row for the draft context comes to the host after each batch, this is the only wait that is left
        if (res[1].n_staged == 0 || res[1].max_graphs < 4) {
            printf("FAILED: the blocks are not queued ahead\n");
            n_fail++;
        }
        if (res[0].n_staged != 0 || res[5].n_staged != 0) {
            printf("FAILED: the switch does not work\n");
            n_fail++;
        }
    }
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
