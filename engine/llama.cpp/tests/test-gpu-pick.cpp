// llama_set_pick(): the device returns the best token of each row and keeps the logits. Tokens, logits and sampler decisions
// must be those of a context without picks, for every number of rows, with ties, grammars, aborted and repeated batches.

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef TEST_CPU_EVENTS
// The hidden rows stay on the device only if it has events, and the CPU backend has none. But it is synchronous, so events that
// do nothing are correct. These functions take the place of those in the shared ggml library.
static const bool cpu_events = getenv("TEST_CPU_EVENTS") != nullptr;

extern "C" {
ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t) { return cpu_events ? (ggml_backend_event_t) new char : nullptr; }
void ggml_backend_event_free(ggml_backend_event_t event) { delete (char *) event; }
void ggml_backend_event_record(ggml_backend_event_t, ggml_backend_t) {}
void ggml_backend_event_synchronize(ggml_backend_event_t) {}
void ggml_backend_event_wait(ggml_backend_t, ggml_backend_event_t) {}
}
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); return false; } } while (0)

namespace qwen {
#include "tiny-qwen4exp.h"
}

// a small model with a real vocabulary, so that grammars work. Some tokens have the same logits: their picks are not unique
namespace stub {

static constexpr int N_EMBD = 32;
static constexpr int N_VOC  = 6001;
static constexpr int N_TWIN = 300; // token i has the logits of token i + 3000 for the first N_TWIN words

static void set_tensor_data(ggml_tensor * t, void * no_twins) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = dist(gen);
    }
    if (no_twins == nullptr && std::string(t->name) == "output.weight") {
        for (int i = 200; i < 200 + N_TWIN; ++i) {
            for (int k = 0; k < N_EMBD; ++k) {
                data[i*N_EMBD + k] *= 1.4f; // often the best
                data[(i + 3000)*N_EMBD + k] = data[i*N_EMBD + k];
            }
        }
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr model(bool twins = true) {
    std::vector<std::string> pieces = { "<unk>", "<s>", "</s>", "<0x0A>" };
    for (char c = 33; c < 127; ++c) {
        pieces.push_back(std::string(1, c));
    }
    for (int i = 0; (int) pieces.size() < N_VOC; ++i) {
        pieces.push_back((i % 3 == 0 ? "w" : i % 3 == 1 ? "" : "x") + std::to_string(10 + i));
    }
    std::vector<const char *> list;
    for (const auto & p : pieces) {
        list.push_back(p.c_str());
    }
    std::vector<float>   scores(N_VOC, 0.0f);
    std::vector<int32_t> types (N_VOC, LLAMA_TOKEN_TYPE_NORMAL);
    types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
    types[1] = types[2] = LLAMA_TOKEN_TYPE_CONTROL;
    types[3] = LLAMA_TOKEN_TYPE_BYTE;

    gguf_context_ptr meta(gguf_init_empty());
    gguf_context * g = meta.get();
    gguf_set_val_str(g, "general.architecture",                   "llama");
    gguf_set_val_u32(g, "llama.context_length",                   512);
    gguf_set_val_u32(g, "llama.embedding_length",                 N_EMBD);
    gguf_set_val_u32(g, "llama.feed_forward_length",              32);
    gguf_set_val_u32(g, "llama.block_count",                      1);
    gguf_set_val_u32(g, "llama.attention.head_count",             2);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(g, "tokenizer.ggml.model",                   "llama");
    gguf_set_arr_str (g, "tokenizer.ggml.tokens",     list.data(),   N_VOC);
    gguf_set_arr_data(g, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, scores.data(), N_VOC);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   types.data(),  N_VOC);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices = cpu;
    return llama_model_ptr(llama_model_init_from_user(g, set_tensor_data, twins ? nullptr : g, mp));
}

} // namespace stub

static const int ROWS[] = { 1, 2, 3, 5, 8, 9, 24, 25, 65, 3, 3, 1, 5, 3 };
static constexpr int N_ROWS_MAX = 40; // a batch of 65 rows takes the way without picks

static llama_context_ptr context(llama_model * model, int n_seq = 1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512*n_seq;
    cp.n_batch         = 128;
    cp.n_ubatch        = 96;
    cp.n_seq_max       = n_seq;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    return llama_context_ptr(llama_init_from_model(model, cp));
}

static bool decode(llama_context * ctx, llama_pos pos, int n, int n_out, int n_vocab, unsigned seed) {
    common_batch batch(ctx);
    for (int i = 0; i < n; ++i) {
        batch.add((int) ((pos + i)*31 + seed*7) % (n_vocab - 4) + 4, pos + i, 0, i >= n - n_out);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// what llama_get_pick_ith() has to return
static llama_token best_of(const float * logits, int n_vocab) {
    int  best = 0;
    bool tie  = false;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
            tie  = false;
        } else if (logits[i] == logits[best]) {
            tie = true;
        }
    }
    return tie ? LLAMA_TOKEN_NULL : best;
}

static bool test_rows() {
    llama_model_ptr model = stub::model();
    CHECK(model);
    const int n_vocab = stub::N_VOC;

    int n_picks = 0, n_ties = 0;
    for (const bool lazy : { true, false }) {
        llama_context_ptr ref = context(model.get());
        llama_context_ptr ctx = context(model.get());
        CHECK(ref && ctx);
        CHECK(llama_set_pick(ctx.get(), N_ROWS_MAX, false));
        llama_set_pick_lazy(ctx.get(), lazy);

        std::mt19937 rng(1);
        llama_pos pos = 0;
        for (const int n : ROWS) {
            CHECK(decode(ref.get(), pos, n, n, n_vocab, 0) && decode(ctx.get(), pos, n, n, n_vocab, 0));
            pos += n;

            // rows in any order, some of them twice, some only by their pick
            for (int k = 0; k < 2*n; ++k) {
                const int i = (int) (rng() % n);
                const float * want = llama_get_logits_ith(ref.get(), i);
                const llama_token id = llama_get_pick_ith(ctx.get(), i);
                CHECK(id == (n <= N_ROWS_MAX ? best_of(want, n_vocab) : LLAMA_TOKEN_NULL));
                (id == LLAMA_TOKEN_NULL ? n_ties : n_picks)++;
                if (rng() % 2) {
                    CHECK(std::memcmp(llama_get_logits_ith(ctx.get(), i), want, n_vocab*sizeof(float)) == 0);
                }
            }
            CHECK(llama_get_pick_ith(ctx.get(), -1) == llama_get_pick_ith(ctx.get(), n - 1));
            CHECK(std::memcmp(llama_get_logits(ctx.get()), llama_get_logits(ref.get()), (size_t) n*n_vocab*sizeof(float)) == 0);
            CHECK(llama_perf_context(ctx.get()).n_reused == llama_perf_context(ref.get()).n_reused);
        }

        // a prompt in two pieces with one output row, tokens without an output have no pick
        CHECK(decode(ref.get(), pos, 120, 1, n_vocab, 3) && decode(ctx.get(), pos, 120, 1, n_vocab, 3));
        CHECK(llama_get_pick_ith(ctx.get(), 119) == best_of(llama_get_logits_ith(ref.get(), 119), n_vocab));
        CHECK(llama_get_pick_ith(ctx.get(), 5) == LLAMA_TOKEN_NULL);
        pos += 120;

        // output rows in two pieces: the device holds the rows of one, so there are no picks
        CHECK(decode(ref.get(), pos, 100, 30, n_vocab, 4) && decode(ctx.get(), pos, 100, 30, n_vocab, 4));
        for (int i = 70; i < 100; ++i) {
            CHECK(llama_get_pick_ith(ctx.get(), i) == LLAMA_TOKEN_NULL);
            CHECK(std::memcmp(llama_get_logits_ith(ctx.get(), i), llama_get_logits_ith(ref.get(), i), n_vocab*sizeof(float)) == 0);
        }
        pos += 100;

        // an aborted batch leaves no pick of the batch before it
        llama_set_abort_callback(ctx.get(), [](void *) { return true; }, nullptr);
        CHECK(!decode(ctx.get(), pos, 3, 3, n_vocab, 5));
        llama_set_abort_callback(ctx.get(), nullptr, nullptr);
        CHECK(llama_get_pick_ith(ctx.get(), 0) == LLAMA_TOKEN_NULL);
        CHECK(decode(ref.get(), pos, 3, 3, n_vocab, 6) && decode(ctx.get(), pos, 3, 3, n_vocab, 6));
        CHECK(std::memcmp(llama_get_logits(ctx.get()), llama_get_logits(ref.get()), 3*n_vocab*sizeof(float)) == 0);

        // off again
        CHECK(llama_set_pick(ctx.get(), 0, false));
        CHECK(std::memcmp(llama_get_logits(ctx.get()), llama_get_logits(ref.get()), 3*n_vocab*sizeof(float)) == 0);
        CHECK(llama_get_pick_ith(ctx.get(), 0) == LLAMA_TOKEN_NULL);
    }
    printf("%s: OK, %d picks, %d rows without a unique best token\n", __func__, n_picks, n_ties);
    return n_picks > 100 && n_ties > 10;
}

// llama_set_pick_top(): the best tokens of each row, and the same picks as without them
static bool test_top() {
    constexpr int N_TOP = 65;
    llama_model_ptr model = stub::model();
    llama_context_ptr ref = context(model.get());
    llama_context_ptr ctx = context(model.get());
    CHECK(model && ref && ctx && llama_set_pick_top(ctx.get(), N_ROWS_MAX, N_TOP));
    llama_set_pick_lazy(ctx.get(), true);

    const int n_vocab = stub::N_VOC;
    std::vector<int> order(n_vocab);
    llama_pos pos = 0;
    for (const int n : ROWS) {
        CHECK(decode(ref.get(), pos, n, n, n_vocab, 0) && decode(ctx.get(), pos, n, n, n_vocab, 0));
        pos += n;
        for (int i = 0; i < n; ++i) {
            const float * want = llama_get_logits_ith(ref.get(), i);
            const llama_token * ids    = nullptr;
            const float *       logits = nullptr;
            const int32_t n_got = llama_get_top_ith(ctx.get(), i, &ids, &logits);
            CHECK(n_got == (n <= N_ROWS_MAX ? N_TOP : 0));
            CHECK(llama_get_pick_ith(ctx.get(), i) == (n <= N_ROWS_MAX ? best_of(want, n_vocab) : LLAMA_TOKEN_NULL));
            for (int k = 0; k < n_vocab; ++k) {
                order[k] = k;
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return want[a] > want[b]; });
            for (int k = 0; k < n_got; ++k) {
                CHECK(ids[k] == order[k] && std::memcmp(&logits[k], &want[order[k]], sizeof(float)) == 0);
            }
            if (i % 3 == 0) {
                CHECK(std::memcmp(llama_get_logits_ith(ctx.get(), i), want, n_vocab*sizeof(float)) == 0);
            }
        }
    }
    printf("%s: OK\n", __func__);
    return true;
}

// interleaved sequences: the memory can reorder the rows
static bool test_sequences() {
    llama_model_ptr model = stub::model();
    llama_context_ptr ref = context(model.get(), 3);
    llama_context_ptr ctx = context(model.get(), 3);
    CHECK(model && ref && ctx && llama_set_pick(ctx.get(), N_ROWS_MAX, false));
    llama_set_pick_lazy(ctx.get(), true);
    for (int round = 0; round < 4; ++round) {
        for (llama_context * c : { ref.get(), ctx.get() }) {
            common_batch batch(c);
            for (int i = 0; i < 15; ++i) {
                batch.add(10 + round*50 + i, round*5 + i/3, (i + round) % 3, i % 4 != 1);
            }
            CHECK(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        for (int i = 0; i < 15; ++i) {
            if (i % 4 != 1) {
                const float * want = llama_get_logits_ith(ref.get(), i);
                const llama_token id = llama_get_pick_ith(ctx.get(), i);
                CHECK(id == LLAMA_TOKEN_NULL || id == best_of(want, stub::N_VOC));
                CHECK(std::memcmp(llama_get_logits_ith(ctx.get(), i), want, stub::N_VOC*sizeof(float)) == 0);
            }
        }
    }
    printf("%s: OK\n", __func__);
    return true;
}

// top: the device also makes the list of the best 64 tokens. twins: some of them have the same logits, then the order is not unique and the host has to look
static bool test_samplers(const bool top, const bool twins) {
    llama_model_ptr model = stub::model(twins);
    llama_context_ptr ref = context(model.get());
    llama_context_ptr ctx = context(model.get());
    CHECK(model && ref && ctx && (top ? llama_set_pick_top(ctx.get(), N_ROWS_MAX, 65) : llama_set_pick(ctx.get(), N_ROWS_MAX, false)));

    struct test { const char * name; bool picks; std::function<void(common_params_sampling &)> set; };
    const std::vector<test> tests = {
        { "greedy",      true,  [](common_params_sampling &)     { } },
        { "top-k off",   true,  [](common_params_sampling & p)   { p.top_k = 0; } },
        { "no limits",   true,  [](common_params_sampling & p)   { p.top_k = 0; p.top_p = 1.0f; p.min_p = 0.0f; } },
        { "grammar",     true,  [](common_params_sampling & p)   { p.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= [w0-9]+" }; } },
        { "words",       true,  [](common_params_sampling & p)   { p.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= (\"x\" [0-9]+)+" }; } },
        { "bans",        true,  [](common_params_sampling & p)   { for (int t = 200; t < 500; t += 3) { p.logit_bias.push_back({ t, -INFINITY }); } } },
        { "temperature", false, [](common_params_sampling & p)   { p.temp = 0.8f; p.seed = 7; } },
        { "top-k 64",    false, [](common_params_sampling & p)   { p.temp = 1.0f; p.top_k = 64; p.top_p = 0.95f; p.min_p = 0.0f; p.seed = 7; } },
        { "top-k 65",    false, [](common_params_sampling & p)   { p.temp = 1.0f; p.top_k = 65; p.top_p = 0.95f; p.min_p = 0.0f; p.seed = 7; } },
        { "and words",   false, [](common_params_sampling & p)   { p.temp = 1.0f; p.top_k = 20; p.seed = 7; p.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= (\"x\" [0-9]+)+" }; } },
        // all of these come in front of the top-k and change the scores, or need all of them: the host has to do it
        { "all: penalty",  false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.penalty_repeat = 1.3f; } },
        { "all: presence", false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.penalty_present = 0.5f; } },
        { "all: dry",      false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.dry_multiplier = 0.5f; } },
        { "all: bias",     false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.logit_bias.push_back({ 250, 5.0f }); } },
        { "all: bans",     false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; for (int t = 200; t < 500; t += 3) { p.logit_bias.push_back({ t, -INFINITY }); } } },
        { "all: sigma",    false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.top_n_sigma = 2.0f; } },
        { "all: no top-k", false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 0;  p.seed = 7; } },
        { "all: mirostat", false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 64; p.seed = 7; p.mirostat = 2; } },
        { "all: top-k 65", false, [](common_params_sampling & p) { p.temp = 1.0f; p.top_k = 65; p.seed = 7; } },
        { "penalty",     false, [](common_params_sampling & p)   { p.penalty_repeat = 1.3f; } },
        { "bias",        false, [](common_params_sampling & p)   { p.logit_bias.push_back({ 250, 5.0f }); } },
        { "probs",       false, [](common_params_sampling & p)   { p.n_probs = 5; } },
        { "xtc",         false, [](common_params_sampling & p)   { p.xtc_probability = 1.0f; p.xtc_threshold = 0.0f; p.seed = 7; } },
        { "dynatemp",    false, [](common_params_sampling & p)   { p.temp = 0.5f; p.dynatemp_range = 0.5f; p.seed = 7; } },
    };
    for (const test & t : tests) {
        llama_memory_clear(llama_get_memory(ref.get()), true);
        llama_memory_clear(llama_get_memory(ctx.get()), true);

        common_params_sampling params;
        params.temp = 0.0f;
        t.set(params);
        common_sampler_ptr smpl_ref(common_sampler_init(model.get(), params));
        common_sampler_ptr smpl_ctx(common_sampler_init(model.get(), params));
        CHECK(smpl_ref && smpl_ctx);
        CHECK(common_sampler_picks(smpl_ctx.get()) == t.picks);
        const int32_t n_top = common_sampler_n_top(smpl_ctx.get());
        llama_set_pick_lazy(ctx.get(), t.picks || (top && n_top > 0 && n_top < 65));

        int n_picked = 0, n_same = 0;
        llama_pos pos = 0;
        for (const int n : ROWS) {
            CHECK(decode(ref.get(), pos, n, n, stub::N_VOC, 9) && decode(ctx.get(), pos, n, n, stub::N_VOC, 9));
            pos += n;
            for (int i = 0; i < n; ++i) {
                const llama_token want = common_sampler_sample(smpl_ref.get(), ref.get(), i);
                const llama_token got  = common_sampler_sample(smpl_ctx.get(), ctx.get(), i);
                CHECK(want == got);
                n_picked += llama_get_pick_ith(ctx.get(), i) == got;
                n_same++;
                common_sampler_accept(smpl_ref.get(), want, true);
                common_sampler_accept(smpl_ctx.get(), got,  true);
                if (i % 5 == 4) { // a clone goes on in the same way
                    smpl_ctx.reset(common_sampler_clone(smpl_ctx.get()));
                    CHECK(common_sampler_picks(smpl_ctx.get()) == t.picks);
                }
            }
        }
        const auto lists = common_sampler_get_top_stats(smpl_ctx.get());
        printf("%s: %-12s %d tokens are the same, %d of them are the pick, %d lists of the device used, %d not in order\n", __func__, t.name, n_same, n_picked, (int) lists.n_used, (int) lists.n_none);
        const bool can = top && n_top > 0 && n_top < 65;
        CHECK(can || lists.n_used == 0);
        CHECK(!can || strncmp(t.name, "all:", 4) != 0);
        CHECK(!can || t.picks || (twins ? lists.n_none : lists.n_used) > n_same/4); // a chain that takes the pick only looks at the list if the grammar refuses it
    }
    return true;
}

// the guesser: always a valid token, the first one on ties
static bool test_mtp() {
    llama_model_ptr model = qwen::tiny_qwen4exp_model();
    CHECK(model);
    const int n_h = qwen::N_EMBD*qwen::N_HC;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_rs_seq = 4; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(model.get(), cp));
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cp.ctx_other = tgt.get(); cp.n_rs_seq = 0;
    llama_context_ptr ref(llama_init_from_model(model.get(), cp));
    llama_context_ptr mtp(llama_init_from_model(model.get(), cp));
    CHECK(tgt && ref && mtp);
    CHECK(llama_set_pick(mtp.get(), 1, /*first =*/ true));
    llama_set_pick_lazy(mtp.get(), true);

    std::vector<float> h(n_h);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    llama_token tok = 5;
    for (llama_pos pos = 0; pos < 60; ) {
        const int  n   = pos % 4 == 3 ? 3 : 1;
        const bool out = n == 1;
        for (float & v : h) {
            v = dist(gen);
        }
        for (llama_context * c : { ref.get(), mtp.get() }) {
            llama_set_embeddings_nextn(c, true, /*masked =*/ true);
            common_batch batch(c);
            for (int i = 0; i < n; ++i) {
                batch.set_embd_state(batch.add(tok + i, pos + i, 0, out), { h.data(), 1, (size_t) n_h });
            }
            CHECK(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        if (out) {
            const float * want = llama_get_logits_ith(ref.get(), 0);
            const int best = (int) (std::max_element(want, want + qwen::N_VOC) - want);
            tok = llama_get_pick_ith(mtp.get(), 0);
            CHECK(tok == best);
            CHECK(std::memcmp(llama_get_embeddings_nextn_ith(ref.get(), 0), llama_get_embeddings_nextn_ith(mtp.get(), 0), n_h*sizeof(float)) == 0);
            CHECK(std::memcmp(llama_get_logits_ith(mtp.get(), 0), want, qwen::N_VOC*sizeof(float)) == 0);
            tok = std::min(tok, qwen::N_VOC - 4);
        } else {
            CHECK(llama_get_pick_ith(mtp.get(), 0) == LLAMA_TOKEN_NULL);
        }
        pos += n;
    }
    printf("%s: OK\n", __func__);
    return true;
}

// drafts whose passes are queued one behind the other are the drafts of a host that waits for each token
static bool test_chain() {
    llama_model_ptr model = qwen::tiny_qwen4exp_model();
    CHECK(model);
    const int n_h = qwen::N_EMBD*qwen::N_HC;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_rs_seq = 4; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(model.get(), cp));
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cp.ctx_other = tgt.get(); cp.n_rs_seq = 0;
    llama_context_ptr ref(llama_init_from_model(model.get(), cp));
    llama_context_ptr dft(llama_init_from_model(model.get(), cp));
    CHECK(tgt && ref && dft);
    llama_set_embeddings_nextn(ref.get(), true, /*masked =*/ true);
    llama_set_embeddings_nextn(dft.get(), true, /*masked =*/ true);

    CHECK(!llama_set_draft_chain(dft.get(), 4)); // needs the picks
    CHECK(llama_set_pick(dft.get(), 1, /*first =*/ true));
    CHECK(llama_set_draft_chain(dft.get(), 4));
    llama_set_pick_lazy(dft.get(), true);

    std::vector<float> h(n_h), h_ref(n_h);
    std::mt19937 gen(3);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    int n_tokens = 0;
    std::vector<int> seen(qwen::N_VOC, 0);
    int n_reused_first = 0;
    llama_pos pos = 0;
    for (int round = 0; round < 60; ++round) {
        const int n_draft = 1 + (int) (gen() % 4);
        for (float & v : h) {
            v = dist(gen);
        }
        const llama_token first = (llama_token) (gen() % qwen::N_VOC);

        llama_tokens want;
        llama_token tok = first;
        h_ref = h;
        for (int i = 0; i < n_draft; ++i) {
            common_batch batch(ref.get());
            batch.set_embd_state(batch.add(tok, pos + i, 0, true), { h_ref.data(), 1, (size_t) n_h });
            CHECK(llama_process(ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            const float * logits = llama_get_logits_ith(ref.get(), 0);
            tok = (llama_token) (std::max_element(logits, logits + qwen::N_VOC) - logits);
            want.push_back(tok);
            std::copy_n(llama_get_embeddings_nextn_ith(ref.get(), 0), n_h, h_ref.begin());
        }

        const std::vector<float> other(n_h, 7.0f); // must be ignored
        for (int i = 0; i < n_draft; ++i) {
            common_batch batch(dft.get());
            batch.set_embd_state(batch.add(i == 0 ? first : 0, pos + i, 0, true), { i == 0 ? h.data() : other.data(), 1, (size_t) n_h });
            llama_set_draft_chain_pass(dft.get(), i, i + 1 == n_draft);
            CHECK(llama_process(dft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        llama_set_draft_chain_pass(dft.get(), -1, false);
        for (int i = 0; i < n_draft; ++i) {
            CHECK(llama_get_draft_chain_token(dft.get(), i) == want[i]);
            seen[want[i]]++;
            n_tokens++;
        }
        CHECK(llama_get_draft_chain_token(dft.get(), n_draft) == LLAMA_TOKEN_NULL);

        // then a pass without outputs over the kept part, and now and then a normal one with an output
        const int n_kept = 1 + (int) (gen() % (n_draft + 1));
        const bool out   = round % 7 == 3;
        for (llama_context * c : { ref.get(), dft.get() }) {
            llama_memory_seq_rm(llama_get_memory(c), 0, pos, -1);
            common_batch batch(c);
            for (int i = 0; i < n_kept; ++i) {
                batch.set_embd_state(batch.add((first + 5*i) % qwen::N_VOC, pos + i, 0, out && i + 1 == n_kept), { h.data(), 1, (size_t) n_h });
            }
            CHECK(llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        }
        if (out) {
            CHECK(std::memcmp(llama_get_logits_ith(dft.get(), n_kept - 1), llama_get_logits_ith(ref.get(), n_kept - 1), qwen::N_VOC*sizeof(float)) == 0);
            CHECK(std::memcmp(llama_get_embeddings_nextn_ith(dft.get(), n_kept - 1), llama_get_embeddings_nextn_ith(ref.get(), n_kept - 1), n_h*sizeof(float)) == 0);
        }
        pos += n_kept;
        if (round == 0) {
            n_reused_first = llama_perf_context(dft.get()).n_reused;
        }
    }
    const int n_seen = (int) std::count_if(seen.begin(), seen.end(), [](int n) { return n > 0; });
    printf("%s: OK, %d tokens (%d different ones) are the same, %d graphs reused\n", __func__, n_tokens, n_seen,
            llama_perf_context(dft.get()).n_reused - n_reused_first);
    return n_seen > 10;
}

// a part of the tokens: the best one of them, with the logits of the full matrix, also after tokens were added and replaced
static bool test_vocab() {
    llama_model_ptr model = qwen::tiny_qwen4exp_model();
    CHECK(model);
    const int n_h = qwen::N_EMBD*qwen::N_HC;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_rs_seq = 4; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context_ptr tgt(llama_init_from_model(model.get(), cp));
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; cp.ctx_other = tgt.get(); cp.n_rs_seq = 0;
    llama_context_ptr ref(llama_init_from_model(model.get(), cp));
    llama_context_ptr dft(llama_init_from_model(model.get(), cp));
    CHECK(tgt && ref && dft);
    llama_set_embeddings_nextn(ref.get(), true, /*masked =*/ true);
    llama_set_embeddings_nextn(dft.get(), true, /*masked =*/ true);

    llama_tokens list;
    for (llama_token id = 126; id >= 0; id -= 3) {
        list.push_back(id);
    }
    const int n_extra = 6;
    CHECK(!llama_set_draft_vocab(dft.get(), list.data(), (int) list.size(), n_extra)); // needs the picks
    CHECK(llama_set_pick(dft.get(), 1, /*first =*/ true));
    llama_tokens twice = list;
    twice.push_back(3);
    CHECK(!llama_set_draft_vocab(dft.get(), twice.data(), (int) twice.size(), n_extra));
    CHECK(llama_set_draft_vocab(dft.get(), list.data(), (int) list.size(), n_extra));
    CHECK(llama_set_draft_chain(dft.get(), 4));

    std::vector<char> known(qwen::N_VOC, 0);
    for (const llama_token id : list) {
        known[id] = 1;
    }
    llama_tokens extra; // the oldest one first

    std::mt19937 gen(5);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h(n_h), h_ref;
    int n_full = 0, n_extra_won = 0;
    for (int round = 0; round < 120; ++round) {
        for (float & v : h) {
            v = dist(gen);
        }
        const auto best_known = [&](const float * logits) {
            int best = -1;
            for (int i = 0; i < qwen::N_VOC; ++i) {
                if (known[i] && (best < 0 || logits[i] > logits[best])) {
                    best = i;
                }
            }
            return (llama_token) best;
        };
        const auto decode_one = [&](llama_context * c, llama_token tok, llama_pos pos, const float * state) {
            common_batch batch(c);
            batch.set_embd_state(batch.add(tok, pos, 0, true), { state, 1, (size_t) n_h });
            return llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        // two chained passes, or one normal pass
        const llama_token first   = (llama_token) (gen() % qwen::N_VOC);
        const bool        chained = round % 3 != 0;
        llama_token tok = first;
        llama_tokens want;
        h_ref = h;
        for (int i = 0; i < (chained ? 2 : 1); ++i) {
            CHECK(decode_one(ref.get(), tok, i, h_ref.data()));
            const float * logits = llama_get_logits_ith(ref.get(), 0);
            tok = best_known(logits);
            want.push_back(tok);
            n_full      += tok == (llama_token) (std::max_element(logits, logits + qwen::N_VOC) - logits);
            n_extra_won += tok % 3 != 0;
            std::copy_n(llama_get_embeddings_nextn_ith(ref.get(), 0), n_h, h_ref.begin());
        }
        for (int i = 0; i < (int) want.size(); ++i) {
            llama_set_draft_chain_pass(dft.get(), chained ? i : -1, i + 1 == (int) want.size());
            CHECK(decode_one(dft.get(), first, i, h.data()));
        }
        llama_set_draft_chain_pass(dft.get(), -1, false);
        if (chained) {
            CHECK(llama_get_draft_chain_token(dft.get(), 0) == want[0] && llama_get_draft_chain_token(dft.get(), 1) == want[1]);
        } else {
            CHECK(llama_get_pick_ith(dft.get(), 0) == want[0]);
            const float * a = llama_get_logits_ith(ref.get(), 0);
            const float * b = llama_get_logits_ith(dft.get(), 0);
            for (int i = 0; i < qwen::N_VOC; ++i) {
                CHECK(b[i] == (known[i] ? a[i] : -INFINITY));
            }
        }
        llama_memory_clear(llama_get_memory(ref.get()), true);
        llama_memory_clear(llama_get_memory(dft.get()), true);

        // add up to three tokens, some of them known already
        if (round % 4 == 1) {
            llama_tokens add;
            int n_new = 0;
            for (int i = 0; i < 3; ++i) {
                const llama_token id = (llama_token) (gen() % qwen::N_VOC);
                add.push_back(id);
                if (!known[id]) {
                    if ((int) extra.size() == n_extra) {
                        known[extra.front()] = 0;
                        extra.erase(extra.begin());
                    }
                    extra.push_back(id);
                    known[id] = 1;
                    n_new++;
                }
            }
            CHECK(llama_add_draft_vocab(dft.get(), add.data(), (int) add.size()) == n_new);
        }
    }
    printf("%s: OK, %d picks are the best of all tokens, %d are added tokens\n", __func__, n_full, n_extra_won);
    return n_full > 20 && n_extra_won > 5;
}

// the draft-mtp driver as the server uses it. Prints all drafts and tokens, which the switches of ICEPICK_OFF must not change
static bool run_spec() {
    llama_model_ptr model = qwen::tiny_qwen4exp_model();
    CHECK(model);

    common_params params;
    params.n_ctx = 512; params.n_batch = 64; params.n_ubatch = 64; params.n_parallel = 1;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 2;
    params.speculative.types        = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max  = 4;
    params.speculative.draft.n_base = 2;
    llama_context_ptr ctx(llama_init_from_model(model.get(), common_context_params_to_llama(params)));
    CHECK(ctx);
    common_params params_dft = common_base_params_to_speculative(params);
    auto dft = common_speculative_init_from_params(params_dft, model.get(), ctx.get());
    CHECK(dft && dft->context());
    params.speculative.draft.ctx_tgt = ctx.get();
    params.speculative.draft.ctx_dft = dft->context();
    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    CHECK(spec);
#ifdef TEST_CPU_EVENTS
    // with events the rows of the target are on the device, and not on the host
    std::vector<float> row(llama_model_n_embd_nextn(model.get()));
    CHECK(llama_get_embeddings_nextn_rows(ctx.get(), 0, 1, row.data()) == cpu_events);
#endif
    auto * mem_tgt = llama_get_memory(ctx.get());
    auto * mem_dft = llama_get_memory(dft->context());

    std::mt19937 gen(11);
    common_batch batch(ctx.get());
    const auto decode = [&]() {
        return llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec.get(), batch);
    };
    int n_drafted = 0;
    for (int request = 0; request < 4; ++request) {
        llama_memory_clear(mem_tgt, true);
        llama_memory_clear(mem_dft, true);
        llama_tokens prompt(5 + request*19);
        for (auto & t : prompt) {
            t = (llama_token) (gen() % qwen::N_VOC);
        }
        batch.clear();
        llama_pos pos = 0;
        for (; pos < (llama_pos) prompt.size(); ++pos) {
            batch.add(prompt[pos], pos, 0, pos + 1 == (llama_pos) prompt.size());
        }
        CHECK(decode());
        const auto best = [&](int i) {
            const float * logits = llama_get_logits_ith(ctx.get(), i);
            return (llama_token) (std::max_element(logits, logits + qwen::N_VOC) - logits);
        };
        llama_token id = best((int) prompt.size() - 1);
        common_speculative_begin(spec.get(), 0, prompt);

        std::vector<uint8_t> state;
        for (int step = 0; step < 40 && pos < 200; ++step) {
            if (step % 6 == 2) { // saved and restored between two steps
                CHECK(common_speculative_get_state(spec.get(), 0, state));
                for (size_t i = 0; i < state.size(); i += 997) {
                    printf("%02x", state[i]);
                }
                if (step % 12 == 2) {
                    common_speculative_set_state(spec.get(), 0, state);
                }
            }
            llama_tokens draft;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp = {};
            dp.drafting = step % 5 != 4; // now and then no draft
            dp.pos0     = pos;
            dp.id_last  = id;
            dp.prompt   = &prompt;
            dp.result   = &draft;
            common_speculative_draft(spec.get());
            n_drafted += (int) draft.size();

            batch.clear();
            batch.add(id, pos, 0, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch.add(draft[i], pos + 1 + (llama_pos) i, 0, true);
            }
            llama_memory_seq_rm(mem_dft, 0, pos, -1);
            CHECK(decode());
            // random weights accept nothing, so accept a random number of tokens
            const int n_accepted = (int) (gen() % (draft.size() + 1));
            id = best(n_accepted);
            if (!draft.empty()) {
                common_speculative_accept(spec.get(), 0, (uint16_t) n_accepted, (uint16_t) n_accepted);
            }
            pos += 1 + n_accepted;
            CHECK(llama_memory_seq_rm(mem_tgt, 0, pos, -1));
            llama_memory_seq_rm(mem_dft, 0, pos, -1);

            printf(" [");
            for (const llama_token t : draft) {
                printf("%d ", t);
            }
            printf("%d]", id);
        }
    }
    printf("\n");
    return n_drafted > 100;
}

static std::string self;

static bool test_spec() {
    std::string want;
    for (const char * events : { "", "TEST_CPU_EVENTS=1 " }) {
#ifndef TEST_CPU_EVENTS
        if (*events) {
            continue;
        }
#endif
        for (const char * off : { "gpu-pick,guess-chain,dev-state,input-wait", "", "gpu-pick", "guess-chain", "dev-state", "input-wait" }) {
            FILE * f = popen((std::string(events) + "ICEPICK_OFF=" + off + " " + self + " spec-run").c_str(), "r");
            CHECK(f);
            std::string got;
            char buf[4096];
            for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0; ) {
                got.append(buf, n);
            }
            CHECK(pclose(f) == 0);
            CHECK(got.size() > 1000);
            if (want.empty()) {
                want = got;
            }
            printf("%s: %swithout '%s': %zu characters, %s\n", __func__, events, off, got.size(), got == want ? "the same" : "DIFFERENT");
            CHECK(got == want);
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    common_init();
    llama_backend_init();
    const std::string only = argc > 1 ? argv[1] : "";
    self = argv[0];
    if (only == "spec-run") {
        return run_spec() ? 0 : 1;
    }
    const std::vector<std::pair<std::string, bool (*)()>> tests = {
        { "rows", test_rows }, { "sequences", test_sequences }, { "samplers", [] { return test_samplers(false, true); } }, { "mtp", test_mtp },
        { "top", test_top }, { "top-samplers", [] { return test_samplers(true, false) && test_samplers(true, true); } },
        { "chain", test_chain }, { "vocab", test_vocab }, { "spec", test_spec },
    };
    bool ok = true;
    for (const auto & [name, fn] : tests) {
        if (only.empty() || only == name) {
            ok = fn() && ok;
        }
    }
    llama_backend_free();
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
