// Draft verification has shortcuts that skip most of the sampling work. Each one has to choose the same tokens and
// leave the same sampler state as common_sampler_sample() + common_sampler_accept(). No model file is needed: the
// model is a stub with a small real vocabulary, and the test writes the logits itself.

#include "testing.h"

#include "../tools/server/server-common.h"

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static constexpr int N_POS = 24; // positions verified at once

static void fill_tensor(ggml_tensor * tensor, void * /*userdata*/) {
    std::vector<float> data(ggml_nelements(tensor), 0.01f);
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

static void fill_random(ggml_tensor * tensor, void * /*userdata*/) {
    static std::mt19937 rng(5);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<float> data(ggml_nelements(tensor));
    for (float & x : data) {
        x = dist(rng);
    }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

struct fixture {
    std::vector<std::string> pieces;
    llama_model_ptr   model;
    llama_context_ptr ctx;
    int n_vocab = 0;

    explicit fixture(bool random = false) {
        pieces = { "<unk>", "<s>", "</s>", "<tool_call>", "</tool_call>", "<think>", "</think>" };
        const size_t n_special = pieces.size();
        pieces.push_back("<0x0A>");
        for (char c = 33; c < 127; ++c) {
            pieces.push_back(std::string(1, c));
        }
        for (const char * word : { "call", "read", "file", "text", "tool", "12", "34", "ab", "cd" }) {
            pieces.push_back(word);
        }
        for (int i = 0; pieces.size() < 12001; ++i) {
            pieces.push_back("w" + std::to_string(i));
        }
        n_vocab = (int) pieces.size();

        std::vector<const char *> list;
        std::vector<float>        scores(n_vocab, 0.0f);
        std::vector<int32_t>      types(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
        for (const auto & piece : pieces) {
            list.push_back(piece.c_str());
        }
        types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
        types[1] = LLAMA_TOKEN_TYPE_CONTROL;
        types[2] = LLAMA_TOKEN_TYPE_CONTROL;
        for (size_t i = 3; i < n_special; ++i) {
            types[i] = LLAMA_TOKEN_TYPE_USER_DEFINED;
        }
        types[n_special] = LLAMA_TOKEN_TYPE_BYTE;

        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
        gguf_set_val_u32(meta.get(), "llama.context_length",                   256);
        gguf_set_val_u32(meta.get(), "llama.embedding_length",                 32);
        gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              32);
        gguf_set_val_u32(meta.get(), "llama.block_count",                      1);
        gguf_set_val_u32(meta.get(), "llama.attention.head_count",             2);
        gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "llama");
        gguf_set_arr_str (meta.get(), "tokenizer.ggml.tokens",     list.data(),   n_vocab);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   types.data(),  n_vocab);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.eos_token_id", 2);

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t devs[] = { nullptr };
        mparams.devices = devs;
        model.reset(llama_model_init_from_user(meta.get(), random ? fill_random : fill_tensor, nullptr, mparams));
        GGML_ASSERT(model);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;
        cparams.no_perf         = true;
        ctx.reset(llama_init_from_model(model.get(), cparams));
        GGML_ASSERT(ctx);

        decode();
    }

    void decode() {
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
        common_batch batch(ctx.get());
        for (int i = 0; i < N_POS; ++i) {
            batch.add(8 + i, i, 0, true);
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }

    float * logits(int pos) {
        return llama_get_logits_ith(ctx.get(), pos);
    }

    llama_token id(const std::string & piece) const {
        const auto it = std::find(pieces.begin(), pieces.end(), piece);
        GGML_ASSERT(it != pieces.end());
        return (llama_token) (it - pieces.begin());
    }

    llama_tokens ids(const std::vector<std::string> & text) const {
        llama_tokens result;
        for (const auto & piece : text) {
            result.push_back(id(piece));
        }
        return result;
    }

    // random scores, with `best` as the sole maximum
    void write_logits(int pos, llama_token best, std::mt19937 & rng) {
        std::normal_distribution<float> dist(0.0f, 3.0f);
        float * out = logits(pos);
        float   top = -INFINITY;
        for (int i = 0; i < n_vocab; ++i) {
            out[i] = dist(rng);
            top    = std::max(top, out[i]);
        }
        out[best] = top + 1.0f;
    }
};

static std::vector<int32_t> positions(size_t n) {
    std::vector<int32_t> result(n);
    for (size_t i = 0; i < n; ++i) {
        result[i] = (int32_t) i;
    }
    return result;
}

// the grammar, its trigger and the reasoning budget are opaque: compare what they allow next
static bool same_state(const fixture & f, common_sampler * a, common_sampler * b) {
    for (llama_token id = 0; id < f.n_vocab; ++id) {
        if (common_sampler_keeps(a, id) != common_sampler_keeps(b, id)) {
            return false;
        }
    }
    return common_sampler_last(a) == common_sampler_last(b);
}

// what the server does for a greedy request
static llama_tokens verify_greedy(
        fixture & f, common_sampler * smpl, const common_params_sampling & params, const llama_tokens & draft, size_t & n_fast) {
    const auto idxs = positions(draft.size() + 1);
    n_fast = server_accept_greedy_prefix(smpl, params, f.ctx.get(), idxs, draft);
    llama_tokens result(draft.begin(), draft.begin() + n_fast);
    const auto rest = common_sampler_sample_and_accept_n(smpl, f.ctx.get(),
            { idxs.begin() + n_fast, idxs.end() }, { draft.begin() + n_fast, draft.end() });
    result.insert(result.end(), rest.begin(), rest.end());
    return result;
}

static common_params_sampling greedy_params() {
    common_params_sampling params;
    params.temp = 0.0f;
    params.seed = 7;
    return params;
}

static common_params_sampling lazy_tool_params(const fixture & f, common_grammar_trigger_type type) {
    auto params = greedy_params();
    params.grammar      = { COMMON_GRAMMAR_TYPE_TOOL_CALLS, "root ::= \"<tool_call>\" \"call\" \"(\" [0-9]+ \")\" \"</tool_call>\"" };
    params.grammar_lazy = true;
    common_grammar_trigger trigger;
    trigger.type  = type;
    trigger.value = "<tool_call>";
    if (type == COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN) {
        trigger.token = f.id("<tool_call>");
    }
    params.grammar_triggers.push_back(trigger);
    return params;
}

// verify `text` in drafts of `n_draft` tokens, once with the shortcut and once without it
static size_t check_greedy(testing & t, fixture & f, common_params_sampling params, const llama_tokens & text, size_t n_draft, uint32_t seed) {
    common_sampler_ptr fast(common_sampler_init(f.model.get(), params));
    common_sampler_ptr full(common_sampler_init(f.model.get(), params));
    std::mt19937 rng(seed);

    size_t n_total = 0;
    for (size_t pos = 0; pos < text.size(); ) {
        const size_t n = std::min(n_draft, text.size() - pos - 1);
        const llama_tokens draft(text.begin() + pos, text.begin() + pos + n);
        for (size_t i = 0; i <= n; ++i) {
            f.write_logits((int) i, text[pos + i], rng);
        }
        size_t n_fast = 0;
        const auto actual   = verify_greedy(f, fast.get(), params, draft, n_fast);
        const auto expected = common_sampler_sample_and_accept_n(full.get(), f.ctx.get(), positions(n + 1), draft);
        n_total += n_fast;
        if (actual != expected || !same_state(f, fast.get(), full.get())) {
            t.assert_true("same tokens and state at " + std::to_string(pos), false);
            return n_total;
        }
        pos += actual.size();
    }
    return n_total;
}

// the rows of a draft that the device has picked stay on the device: only a row without a pick is copied to the host
static void test_greedy_picks(testing & t) {
    fixture f(/*random =*/ true);
    llama_tokens best;
    for (int i = 0; i < N_POS; ++i) {
        const float * row = f.logits(i);
        best.push_back((llama_token) (std::max_element(row, row + f.n_vocab) - row));
        GGML_ASSERT(server_is_unique_max(row, f.n_vocab, best.back()));
    }
    if (!llama_set_pick(f.ctx.get(), N_POS, /*first =*/ false)) {
        t.assert_true("picks on the CPU device", false);
        return;
    }
    llama_set_pick_lazy(f.ctx.get(), true);

    for (const int wrong : { -1, 0, 7 }) { // the position of the first refused token, or none
        f.decode();
        std::vector<float *> rows; // where a copied row would be written
        llama_set_pick_lazy(f.ctx.get(), true);
        for (int i = 0; i < N_POS; ++i) {
            t.assert_equal("pick", best[i], llama_get_pick_ith(f.ctx.get(), i));
            rows.push_back(f.logits(i));
        }
        f.decode();
        for (float * row : rows) {
            std::fill_n(row, f.n_vocab, NAN);
        }
        llama_tokens draft(best.begin(), best.end() - 1);
        if (wrong >= 0) {
            draft[wrong] = (draft[wrong] + 1) % f.n_vocab;
        }
        auto params = greedy_params();
        common_sampler_ptr smpl(common_sampler_init(f.model.get(), params));
        const size_t n = server_accept_greedy_prefix(smpl.get(), params, f.ctx.get(), positions(N_POS), draft);
        t.assert_equal("accepted", wrong < 0 ? draft.size() : (size_t) wrong, n);
        int n_copied = 0;
        for (const float * row : rows) {
            n_copied += !std::isnan(row[0]);
        }
        t.assert_equal("copied rows", 0, n_copied);
    }
}

static void test_greedy_grammar(testing & t, fixture & f) {
    const auto call = f.ids({ "text", "a", "<tool_call>", "call", "(", "12", "3", "4", ")", "</tool_call>", "</s>" });

    for (const auto type : { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN }) {
        for (const size_t n_draft : { 1, 2, 4, 10 }) {
            const size_t n = check_greedy(t, f, lazy_tool_params(f, type), call, n_draft, 11);
            t.assert_true("text before a call and the call itself use the shortcut, type " + std::to_string(type) +
                    ", draft " + std::to_string(n_draft), n > 0);
            if (n_draft == 10) {
                t.assert_equal("everything but the end token", call.size() - 1, n);
            }
        }
    }

    // a required call or a JSON answer constrains the first token already
    auto required = lazy_tool_params(f, COMMON_GRAMMAR_TRIGGER_TYPE_WORD);
    required.grammar_lazy = false;
    required.grammar_triggers.clear();
    t.assert_equal("eager grammar", (size_t) 8, check_greedy(t, f, required, { call.begin() + 2, call.end() }, 9, 12));
}

static void test_greedy_grammar_refusal(testing & t, fixture & f) {
    // inside the call the model prefers a token that the grammar forbids: only the full path can choose the next best
    auto params = lazy_tool_params(f, COMMON_GRAMMAR_TRIGGER_TYPE_WORD);
    common_sampler_ptr fast(common_sampler_init(f.model.get(), params));
    common_sampler_ptr full(common_sampler_init(f.model.get(), params));
    std::mt19937 rng(21);

    const auto wanted = f.ids({ "<tool_call>", "call", "read", "12", ")" });
    for (size_t i = 0; i < wanted.size(); ++i) {
        f.write_logits((int) i, wanted[i], rng);
    }
    const llama_tokens draft(wanted.begin(), wanted.end() - 1);

    size_t n_fast = 0;
    const auto actual   = verify_greedy(f, fast.get(), params, draft, n_fast);
    const auto expected = common_sampler_sample_and_accept_n(full.get(), f.ctx.get(), positions(wanted.size()), draft);
    t.assert_equal("stops before the refused token", (size_t) 2, n_fast);
    t.assert_true("same tokens", actual == expected);
    t.assert_equal("the grammar chose the third token", f.id("("), actual[2]);
    t.assert_true("same state", same_state(f, fast.get(), full.get()));
}

static void test_greedy_reasoning(testing & t, fixture & f) {
    // a call inside the thinking block must not trigger the grammar, and the block ends it again
    auto params = lazy_tool_params(f, COMMON_GRAMMAR_TRIGGER_TYPE_WORD);
    params.reasoning_budget_start  = f.ids({ "<think>" });
    params.reasoning_budget_end    = { f.ids({ "</think>" }) };
    params.reasoning_budget_forced = f.ids({ "</think>" });

    const auto text = f.ids({ "<think>", "a", "<tool_call>", "text", "b", "</think>", "c", "<tool_call>", "call", "(", "12", ")", "</tool_call>", "</s>" });
    for (const size_t n_draft : { 1, 3, 13 }) {
        const size_t n = check_greedy(t, f, params, text, n_draft, 31);
        t.assert_true("shortcut used, draft " + std::to_string(n_draft), n > 0);
    }

    // a budget that runs out forces its end tag whatever the logits say
    params.reasoning_budget_tokens = 2;
    common_sampler_ptr smpl(common_sampler_init(f.model.get(), params));
    for (const auto id : f.ids({ "<think>", "a", "b" })) {
        t.assert_true("not forced yet", common_sampler_keeps(smpl.get(), f.id("text")));
        common_sampler_accept(smpl.get(), id, true);
    }
    t.assert_true("forced", !common_sampler_keeps(smpl.get(), f.id("text")));
}

static void test_greedy_random(testing & t, fixture & f) {
    // random mixtures of matches, mismatches, ties, forbidden tokens and ends
    std::mt19937 rng(41);
    const auto call = f.ids({ "text", "a", "<tool_call>", "call", "(", "12", "3", "4", ")", "</tool_call>", "</s>" });
    size_t n_fast_total = 0;
    int    n_bad        = 0;

    for (int trial = 0; trial < 400; ++trial) {
        const auto type = trial % 2 ? COMMON_GRAMMAR_TRIGGER_TYPE_WORD : COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
        auto params = lazy_tool_params(f, type);
        common_sampler_ptr fast(common_sampler_init(f.model.get(), params));
        common_sampler_ptr full(common_sampler_init(f.model.get(), params));

        for (size_t pos = 0; pos + 1 < call.size(); ) {
            const size_t n = std::min<size_t>(1 + rng() % 8, call.size() - pos - 1);
            llama_tokens draft(call.begin() + pos, call.begin() + pos + n);
            for (size_t i = 0; i <= n; ++i) {
                f.write_logits((int) i, call[pos + i], rng);
                switch (rng() % 12) {
                    case 0: f.logits((int) i)[8 + rng() % 90] = f.logits((int) i)[call[pos + i]]; break; // tie
                    case 1: f.logits((int) i)[f.id("tool")]   = 100.0f;                           break; // often forbidden
                    case 2: if (i < n) { draft[i] = f.id("ab"); }                                 break; // bad guess
                    default: break;
                }
            }
            size_t n_fast = 0;
            const auto actual   = verify_greedy(f, fast.get(), params, draft, n_fast);
            const auto expected = common_sampler_sample_and_accept_n(full.get(), f.ctx.get(), positions(n + 1), draft);
            n_fast_total += n_fast;
            if (actual != expected || !same_state(f, fast.get(), full.get())) {
                n_bad++;
                break;
            }
            pos += actual.size();
            if (llama_vocab_is_eog(llama_model_get_vocab(f.model.get()), actual.back())) {
                break;
            }
        }
    }
    t.assert_equal("mismatching trials", 0, n_bad);
    t.assert_true("shortcut used", n_fast_total > 400);
}

// `plain` disables the shortcut but not a single score: a zero bias puts a sampler in front of top-k
static common_params_sampling without_shortcut(common_params_sampling params) {
    params.logit_bias.push_back({ 5, 0.0f });
    return params;
}

static bool same_candidates(common_sampler * a, common_sampler * b) {
    const auto * x = common_sampler_get_candidates(a, false);
    const auto * y = common_sampler_get_candidates(b, false);
    if (x->size != y->size || x->selected != y->selected || x->sorted != y->sorted) {
        return false;
    }
    for (size_t i = 0; i < x->size; ++i) {
        // the bits, as a NaN is not equal to itself
        if (memcmp(&x->data[i], &y->data[i], sizeof(llama_token_data)) != 0) {
            return false;
        }
    }
    return true;
}

// the shortcut does not show in the result, only in the work it leaves out: in a new sampler, the entries behind the
// candidates that survive top-k are still zero
static bool used_shortcut(fixture & f, common_sampler * smpl, size_t k) {
    const auto * cur = common_sampler_get_candidates(smpl, false);
    for (size_t i = k; i < k + 200; ++i) {
        if (cur->data[i].id != 0 || cur->data[i].logit != 0.0f) {
            return false;
        }
    }
    GGML_ASSERT(f.n_vocab > (int) k + 200);
    return true;
}

static void test_top_k(testing & t, fixture & f) {
    struct setting {
        const char * name;
        std::function<void(common_params_sampling &)> apply;
        bool shortcut;
    };
    const std::vector<setting> settings = {
        { "defaults",      [](auto &)   { },                                                            true  },
        { "greedy",        [](auto & p) { p.temp = 0.0f; },                                             true  },
        { "top-k 1",       [](auto & p) { p.top_k = 1; },                                               true  },
        { "top-k 20",      [](auto & p) { p.top_k = 20; p.top_p = 1.0f; p.min_p = 0.0f; p.temp = 1.0f; }, true },
        { "top-k only",    [](auto & p) { p.top_k = 10; p.samplers = { COMMON_SAMPLER_TYPE_TOP_K }; },  true  },
        { "narrow top-p",  [](auto & p) { p.top_p = 0.3f; },                                            true  },
        { "min-p, hot",    [](auto & p) { p.min_p = 0.2f; p.temp = 1.7f; },                             true  },
        { "probabilities", [](auto & p) { p.n_probs = 5; p.temp = 0.0f; },                              true  },
        { "typical",       [](auto & p) { p.typ_p = 0.8f; },                                            true  },
        { "xtc",           [](auto & p) { p.xtc_probability = 0.5f; },                                  true  },
        { "dynamic temp",  [](auto & p) { p.dynatemp_range = 0.4f; },                                   true  },
        { "adaptive",      [](auto & p) { p.samplers.push_back(COMMON_SAMPLER_TYPE_ADAPTIVE_P); p.adaptive_target = 0.5f; }, true },
        { "no top-k",      [](auto & p) { p.top_k = 0; },                                               false },
        { "large top-k",   [](auto & p) { p.top_k = 129; },                                             false },
        { "penalty",       [](auto & p) { p.penalty_repeat = 1.2f; },                                   false },
        { "dry",           [](auto & p) { p.dry_multiplier = 1.0f; },                                   false },
        { "sigma",         [](auto & p) { p.top_n_sigma = 2.0f; },                                      false },
        { "temp first",    [](auto & p) { p.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_K }; }, false },
        { "top-p first",   [](auto & p) { p.samplers = { COMMON_SAMPLER_TYPE_TOP_P, COMMON_SAMPLER_TYPE_TOP_K }; }, false },
        { "mirostat",      [](auto & p) { p.mirostat = 2; },                                            false },
    };

    std::mt19937 rng(51);
    for (const auto & s : settings) {
        for (const bool grammar : { false, true }) {
            common_params_sampling params;
            params.seed = 77;
            s.apply(params);
            if (grammar) {
                params.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= [a-m0-4]+" };
            }
            auto params_full = without_shortcut(params);
            common_sampler_ptr fast(common_sampler_init(f.model.get(), params));
            common_sampler_ptr full(common_sampler_init(f.model.get(), params_full));

            int n_bad = 0;
            for (int round = 0; round < 40; ++round) {
                f.write_logits(0, 8 + rng() % 100, rng);
                float * logits = f.logits(0);
                switch (round % 5) {
                    case 1: for (int i = 0; i < 60; ++i) { logits[rng() % f.n_vocab] = 20.0f + 0.01f*(rng() % 5000); } break; // close race
                    case 2: for (int i = 0; i < 30; ++i) { logits[rng() % f.n_vocab] = 25.0f; }                         break; // ties
                    case 4:
                        // random sampling asserts on a NaN in debug builds. The full sort keeps one of the first tokens
                        if (params.temp == 0.0f && params.n_probs == 0) {
                            logits[round % 2 ? f.n_vocab - 1 : (int) (rng() % 5)] = NAN;
                        }
                        break;
                    case 3: for (int i = 50; i < f.n_vocab; ++i) { logits[i] = -INFINITY; }                             break;
                    default: break;
                }
                const auto a = common_sampler_sample(fast.get(), f.ctx.get(), 0);
                const auto b = common_sampler_sample(full.get(), f.ctx.get(), 0);
                n_bad += a != b || !same_candidates(fast.get(), full.get());
                if (round == 0 && !grammar) {
                    // the first list is written into zeroed memory
                    t.assert_equal(std::string("shortcut, ") + s.name, s.shortcut, used_shortcut(f, fast.get(), 129));
                }
                common_sampler_accept(fast.get(), a, true);
                common_sampler_accept(full.get(), b, true);
            }
            t.assert_equal(std::string(s.name) + (grammar ? " with grammar" : ""), 0, n_bad);
        }
    }

    // a budget that forces its end tag changes the scores before top-k
    common_params_sampling params;
    params.seed = 5;
    params.reasoning_budget_start  = f.ids({ "<think>" });
    params.reasoning_budget_end    = { f.ids({ "</think>" }) };
    params.reasoning_budget_forced = f.ids({ "</think>" });
    params.reasoning_budget_tokens = 0;
    common_sampler_ptr smpl(common_sampler_init(f.model.get(), params));
    f.write_logits(0, f.id("text"), rng);
    f.logits(0)[f.id("</think>")] = -50.0f;
    common_sampler_accept(smpl.get(), f.id("<think>"), true);
    t.assert_equal("forced end tag", f.id("</think>"), common_sampler_sample(smpl.get(), f.ctx.get(), 0));
}

static void test_skip(testing & t, fixture & f) {
    enum { NEVER, WITHOUT_GRAMMAR, ALWAYS };
    struct setting {
        const char * name;
        std::function<void(common_params_sampling &)> apply;
        int skips;
    };
    const std::vector<setting> settings = {
        { "greedy",         [](auto & p) { p.temp = 0.0f; },                                             ALWAYS },
        { "greedy, biased", [](auto & p) { p.temp = 0.0f; p.logit_bias.push_back({ 0, -INFINITY }); },   ALWAYS },
        { "greedy, penalty", [](auto & p) { p.temp = 0.0f; p.penalty_repeat = 1.3f; p.dry_multiplier = 1.0f; }, ALWAYS },
        { "defaults",       [](auto &)   { },                                                            WITHOUT_GRAMMAR },
        { "no top-k",       [](auto & p) { p.top_k = 0; },                                               WITHOUT_GRAMMAR },
        { "biased",         [](auto & p) { p.logit_bias.push_back({ 0, -INFINITY }); },                  WITHOUT_GRAMMAR },
        { "penalty",        [](auto & p) { p.penalty_repeat = 1.3f; p.penalty_present = 0.4f; },         WITHOUT_GRAMMAR },
        { "dry",            [](auto & p) { p.dry_multiplier = 1.0f; },                                   WITHOUT_GRAMMAR },
        { "sigma",          [](auto & p) { p.top_n_sigma = 2.0f; },                                      WITHOUT_GRAMMAR },
        { "typical",        [](auto & p) { p.typ_p = 0.8f; },                                            WITHOUT_GRAMMAR },
        { "dynamic temp",   [](auto & p) { p.dynatemp_range = 0.4f; },                                   WITHOUT_GRAMMAR },
        { "probabilities",  [](auto & p) { p.temp = 0.0f; p.n_probs = 3; },                              WITHOUT_GRAMMAR },
        { "xtc",            [](auto & p) { p.xtc_probability = 0.5f; },                                  NEVER },
        { "mirostat",       [](auto & p) { p.mirostat = 1; },                                            NEVER },
        { "mirostat 2",     [](auto & p) { p.mirostat = 2; },                                            NEVER },
        { "adaptive",       [](auto & p) { p.samplers.push_back(COMMON_SAMPLER_TYPE_ADAPTIVE_P); p.adaptive_target = 0.5f; }, NEVER },
    };

    const auto known = f.ids({ "a", "b", "3", "a", "b", "c", "0" });
    for (const auto & s : settings) {
        for (const bool grammar : { false, true }) {
            common_params_sampling params;
            params.seed = 91;
            s.apply(params);
            if (grammar) {
                params.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= [a-m0-4]+" };
            }
            common_sampler_ptr skipped(common_sampler_init(f.model.get(), params));
            common_sampler_ptr sampled(common_sampler_init(f.model.get(), params));
            std::mt19937 rng(71);

            int n_bad  = 0;
            int n_skip = 0;
            for (int round = 0; round < 12; ++round) {
                // a replay: known tokens, then a new one that shows whether the random numbers are still in step
                for (const auto token : known) {
                    f.write_logits(0, 8 + rng() % 100, rng);
                    if (common_sampler_skip(skipped.get())) {
                        n_skip++;
                    } else {
                        common_sampler_sample(skipped.get(), f.ctx.get(), 0);
                    }
                    common_sampler_sample(sampled.get(), f.ctx.get(), 0);
                    common_sampler_accept(skipped.get(), token, true);
                    common_sampler_accept(sampled.get(), token, true);
                }
                f.write_logits(0, 8 + rng() % 100, rng);
                for (int i = 0; i < 40; ++i) {
                    f.logits(0)[8 + rng() % 90] = 20.0f + 0.001f*(rng() % 1000);
                }
                const auto a = common_sampler_sample(skipped.get(), f.ctx.get(), 0);
                const auto b = common_sampler_sample(sampled.get(), f.ctx.get(), 0);
                n_bad += a != b || !same_candidates(skipped.get(), sampled.get());
                common_sampler_accept(skipped.get(), a, true);
                common_sampler_accept(sampled.get(), b, true);
            }
            const std::string name = std::string(s.name) + (grammar ? " with grammar" : "");
            t.assert_equal(name, 0, n_bad);
            t.assert_equal("skipped, " + name, s.skips == ALWAYS || (s.skips == WITHOUT_GRAMMAR && !grammar) ? 12*(int) known.size() : 0, n_skip);
        }
    }
}

static void test_top_k_verify(testing & t, fixture & f) {
    // whole drafts with sampling: the RNG has to stay in step over accepted, refused and resampled tokens
    std::mt19937 rng(61);
    const auto call = f.ids({ "text", "a", "<tool_call>", "call", "(", "12", "3", "4", ")", "</tool_call>", "</s>" });
    int n_bad = 0;
    for (int trial = 0; trial < 200; ++trial) {
        auto params = lazy_tool_params(f, trial % 2 ? COMMON_GRAMMAR_TRIGGER_TYPE_WORD : COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN);
        params.seed  = trial;
        params.temp  = 1.2f;
        params.top_k = 1 + trial % 60;
        auto params_full = without_shortcut(params);
        common_sampler_ptr fast(common_sampler_init(f.model.get(), params));
        common_sampler_ptr full(common_sampler_init(f.model.get(), params_full));
        for (size_t pos = 0; pos + 1 < call.size(); ) {
            const size_t n = std::min<size_t>(1 + rng() % 8, call.size() - pos - 1);
            const llama_tokens draft(call.begin() + pos, call.begin() + pos + n);
            for (size_t i = 0; i <= n; ++i) {
                f.write_logits((int) i, call[pos + i], rng);
                f.logits((int) i)[call[pos + i]] += 3.0f*(rng() % 3);
            }
            const auto a = common_sampler_sample_and_accept_n(fast.get(), f.ctx.get(), positions(n + 1), draft);
            const auto b = common_sampler_sample_and_accept_n(full.get(), f.ctx.get(), positions(n + 1), draft);
            if (a != b || !same_state(f, fast.get(), full.get())) {
                n_bad++;
                break;
            }
            // continue the script where the target left it, whatever was sampled outside of the call
            if (a.back() != call[pos + a.size() - 1]) {
                break;
            }
            pos += a.size();
        }
    }
    t.assert_equal("mismatching trials", 0, n_bad);
}

// the n-gram matcher forgets everything after five drafts in a row with less than a quarter accepted
static void test_ngram_accounting(testing & t) {
    const auto drafts_after = [&](int32_t n_max, uint16_t n_accepted, uint16_t n_replay = 0) {
        common_params_speculative params;
        params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
        common_speculative_ptr spec(common_speculative_init(params, 1));

        // an earlier request holds the text that follows; the current prompt only ends with the key
        llama_tokens earlier(200);
        for (size_t i = 0; i < earlier.size(); ++i) {
            earlier[i] = 1000 + (llama_token) i;
        }
        const llama_tokens prompt(earlier.begin() + 100, earlier.begin() + 130);
        common_speculative_begin(spec.get(), 0, earlier);
        common_speculative_begin(spec.get(), 0, prompt);

        const auto draft = [&]() {
            llama_tokens result;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max    = n_max;
            dp.pos0     = (llama_pos) prompt.size();
            dp.id_last  = earlier[130];
            dp.prompt   = &prompt;
            dp.result   = &result;
            common_speculative_draft(spec.get());
            return result.size();
        };
        const size_t n_first = draft();
        for (int i = 0; i < 5; ++i) {
            common_speculative_accept(spec.get(), 0, n_accepted, n_accepted + n_replay);
            if (i < 4) {
                draft();
            }
        }
        return std::make_pair(n_first, draft());
    };

    using sizes = std::pair<size_t, size_t>;
    t.assert_true("full drafts, few accepted: reset",    drafts_after(-1, 3) == sizes(64, 0));
    t.assert_true("full drafts, enough accepted",        drafts_after(-1, 16) == sizes(64, 64));
    t.assert_true("the replayed token of the target does not count", drafts_after(-1, 15, 1) == sizes(64, 0));
    t.assert_true("enough accepted, with a replay",      drafts_after(-1, 16, 1) == sizes(64, 64));
    t.assert_true("cut to 8, 3 of 8 accepted: no reset", drafts_after(8, 3) == sizes(8, 8));
    t.assert_true("cut to 8, 1 of 8 accepted: reset",    drafts_after(8, 1) == sizes(8, 0));
}

int main() {
    testing t(std::cout);
    if (const char * verbose = getenv("LLAMA_TEST_VERBOSE")) {
        t.verbose = std::string(verbose) == "1";
    }

    llama_backend_init();
    t.test("ngram_accounting", test_ngram_accounting);
    t.test("greedy_picks",     test_greedy_picks);
    {
        fixture f;
        t.test("greedy_grammar",         [&](testing & t) { test_greedy_grammar(t, f); });
        t.test("greedy_grammar_refusal", [&](testing & t) { test_greedy_grammar_refusal(t, f); });
        t.test("greedy_reasoning",       [&](testing & t) { test_greedy_reasoning(t, f); });
        t.test("greedy_random",          [&](testing & t) { test_greedy_random(t, f); });
        t.test("top_k",                  [&](testing & t) { test_top_k(t, f); });
        t.test("skip",                   [&](testing & t) { test_skip(t, f); });
        t.test("top_k_verify",           [&](testing & t) { test_top_k_verify(t, f); });
    }
    llama_backend_free();
    return t.summary();
}
