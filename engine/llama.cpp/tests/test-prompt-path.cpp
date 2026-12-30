// The host part of a request, from the JSON body to the sampler: how long each step takes and what comes out. Needs no device, a GGUF file
// with the vocabulary and the chat template is enough (also only the head of a large file).
//
//   test-prompt-path <bodies.jsonl> <rounds> <server arguments: -m model.gguf --jinja ...>
//
// Each line of the file is {"set": name, "k": number, "body": text of the request}. The requests run in this order, like in a chat.
// Prints one line per set with the milliseconds of each step, and one hash over everything that decides the answer: compare it between two builds,
// or with and without ICEPICK_OFF.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"

#include "../ggml/src/ggml-icepick.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

enum step { STEP_JSON, STEP_TEMPLATE, STEP_TOKENS, STEP_SCHEMA, STEP_SPANS, STEP_SAMPLER, STEP_PREFIX, STEP_FEED, N_STEPS };
static const char * step_names[N_STEPS] = { "json", "template", "tokens", "schema", "spans", "sampler", "compare", "feed" };

struct hash {
    uint64_t h = 1469598103934665603ull;
    void add(const void * data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ ((const uint8_t *) data)[i])*1099511628211ull;
        }
    }
    void add(const std::string & s) { const size_t n = s.size(); add(&n, sizeof(n)); add(s.data(), n); }
};

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <bodies.jsonl> <rounds> <server arguments>\n", argv[0]);
        return 0; // no file, nothing to test
    }
    const std::string path = argv[1];
    const int rounds = std::max(1, atoi(argv[2]));

    std::vector<char *> args = { argv[0] };
    args.insert(args.end(), argv + 3, argv + argc);

    common_params params;
    common_init();
    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    common_log_set_verbosity_thold(getenv("VERBOSE") ? 9 : LOG_LEVEL_ERROR);
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "no model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());

    // as in server_context_impl::init()
    server_chat_params chat;
    chat.use_jinja            = params.use_jinja;
    chat.prefill_assistant    = params.prefill_assistant;
    chat.reasoning_format     = params.reasoning_format;
    chat.chat_template_kwargs = params.default_template_kwargs;
    chat.tmpls                = common_chat_templates_init(model.get(), params.chat_template);
    chat.enable_thinking      = params.enable_reasoning != 0 && common_chat_templates_support_enable_thinking(chat.tmpls.get());
    chat.reasoning_budget     = params.sampling.reasoning_budget_tokens;
    chat.force_pure_content   = params.force_pure_content_parser;

    std::vector<llama_logit_bias> logit_bias_eog;
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            logit_bias_eog.push_back({ i, -INFINITY });
        }
    }

    struct request { std::string set, body; int k; };
    std::vector<request> requests;
    std::vector<std::string> sets;
    {
        std::ifstream f(path);
        for (std::string line; std::getline(f, line); ) {
            const json j = json::parse(line);
            requests.push_back({ j.at("set").get<std::string>(), j.at("body").get<std::string>(), j.at("k").get<int>() });
            if (sets.empty() || sets.back() != requests.back().set) {
                sets.push_back(requests.back().set);
            }
        }
    }

    printf("%-28s %5s %8s |", "set", "n", "tokens");
    for (const char * name : step_names) {
        printf(" %8s", name);
    }
    printf(" %8s | hash\n", "all");

    hash all;
    size_t n_penalties = 0;
    for (const auto & set : sets) {
        std::map<int, std::vector<std::array<double, N_STEPS>>> times; // per request, all rounds
        std::vector<size_t> n_tokens;
        std::vector<uint64_t> hashes;

        for (int round = 0; round < rounds; ++round) {
            server_tokens prev;
            for (const auto & r : requests) {
                if (r.set != set) {
                    continue;
                }
                std::array<double, N_STEPS> t = {};
                int64_t t0 = ggml_time_us();
                const auto lap = [&](step s) { const int64_t t1 = ggml_time_us(); t[s] += (t1 - t0)/1000.0; t0 = t1; };

                hash h;
                std::string error;
                size_t n = 0;
                try {
                    json body = json::parse(r.body);
                    lap(STEP_JSON);

                    std::vector<raw_buffer> files;
                    common_chat_session session;
                    json data = oaicompat_chat_params_parse(vocab, body, chat, files, session);
                    lap(STEP_TEMPLATE);

                    server_task task(SERVER_TASK_TYPE_COMPLETION);
                    task.tokens = tokenize_chat_prompt(vocab, nullptr, session, files, params.chat_input_special, {});
                    lap(STEP_TOKENS);

                    task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
                    lap(STEP_SCHEMA);

                    task.apply_chat_session(session);
                    lap(STEP_SPANS);

                    common_sampler_ptr smpl(common_sampler_init(model.get(), task.params.sampling));
                    lap(STEP_SAMPLER);

                    size_t n_same = prev.get_common_prefix(task.tokens);
                    n_same += prev.get_common_prefix(task.tokens); // the choice of the slot, then the slot itself
                    lap(STEP_PREFIX);

                    // as in server_slot::init_sampler()
                    const auto feed = [&](common_sampler * dst, int32_t n_history) {
                        const size_t n_all = task.tokens.size();
                        common_sampler_reset(dst);
                        for (size_t i = n_history < 0 ? 0 : n_all - std::min(n_all, (size_t) n_history); i < n_all; ++i) {
                            common_sampler_accept(dst, task.tokens[i], false);
                        }
                    };
                    feed(smpl.get(), icepick_off("feed-tail") ? -1 : common_sampler_n_history(smpl.get()));
                    lap(STEP_FEED);

                    // the last tokens give the same penalties as all of them
                    if (round == 0) {
                        common_params_sampling sp = task.params.sampling;
                        sp.grammar         = {};
                        sp.penalty_repeat  = 1.3f;
                        sp.penalty_freq    = 0.2f;
                        sp.penalty_present = 0.1f;
                        sp.penalty_last_n  = r.k % 3 == 0 ? 64 : r.k % 3 == 1 ? 7 : 700;
                        sp.top_k           = 0;
                        sp.top_p           = 1.0f;
                        common_sampler_ptr a(common_sampler_init(model.get(), sp));
                        common_sampler_ptr b(common_sampler_init(model.get(), sp));
                        feed(a.get(), -1);
                        feed(b.get(), common_sampler_n_history(b.get()));
                        std::vector<float> logits[2];
                        for (auto * s : { a.get(), b.get() }) {
                            std::vector<llama_token_data> cur;
                            for (size_t i = 0; i < task.tokens.size(); ++i) {
                                cur.push_back({ task.tokens[i], 1.0f + 0.001f*i, 0.0f });
                            }
                            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
                            for (int i = 0; i < llama_sampler_chain_n(common_sampler_get(s)); ++i) {
                                llama_sampler * x = llama_sampler_chain_get(common_sampler_get(s), i);
                                if (std::string(llama_sampler_name(x)).find("penalties") != std::string::npos) {
                                    llama_sampler_apply(x, &cur_p);
                                    n_penalties++;
                                }
                            }
                            for (const auto & x : cur) { logits[s == b.get()].push_back(x.logit); }
                        }
                        if (logits[0] != logits[1] || common_sampler_last(a.get()) != common_sampler_last(b.get())) {
                            printf("%s %d: THE LAST TOKENS GIVE OTHER PENALTIES THAN ALL OF THEM\n", r.set.c_str(), r.k);
                            return 1;
                        }
                        t0 = ggml_time_us();
                    }

                    n = task.tokens.size();
                    for (size_t i = 0; i < n; ++i) {
                        const llama_token id = task.tokens[i];
                        h.add(&id, sizeof(id));
                    }
                    h.add(session.prompt().str());
                    h.add(data.at("prompt").get<std::string>());
                    const auto & s = task.params.sampling;
                    h.add(common_grammar_value(s.grammar));
                    h.add(s.generation_prompt);
                    h.add(s.print());
                    for (const auto & x : task.params.antiprompt) { h.add(x); }
                    for (const auto & x : s.preserved_tokens) { h.add(&x, sizeof(x)); }
                    for (const auto & x : task.params.message_spans.spans) { const int64_t v[] = { (int64_t) x.pos, (int64_t) x.role }; h.add(v, sizeof(v)); }
                    h.add(&n_same, sizeof(n_same));
                    const llama_token last = common_sampler_last(smpl.get());
                    h.add(&last, sizeof(last));
                    prev = std::move(task.tokens);
                } catch (const std::exception & e) {
                    error = e.what();
                    h.add(error);
                }
                if (round == 0) {
                    n_tokens.push_back(n);
                    hashes.push_back(h.h);
                    if (!error.empty()) {
                        printf("%s %d: %s\n", r.set.c_str(), r.k, error.substr(0, 200).c_str());
                    }
                    if (getenv("EACH")) {
                        printf("  %s %3d %7zu tokens %016" PRIx64 "\n", r.set.c_str(), r.k, n, h.h);
                    }
                } else if (hashes[times[-1].size() % hashes.size()] != h.h) {
                    printf("%s %d: ANOTHER RESULT IN ROUND %d\n", r.set.c_str(), r.k, round);
                    return 1;
                }
                times[-1].push_back({});
                times[r.k].push_back(t);
            }
        }
        times.erase(-1);

        // the middle request of the middle times
        std::array<double, N_STEPS> mid = {};
        double sum = 0;
        for (int s = 0; s < N_STEPS; ++s) {
            std::vector<double> v;
            for (auto & [k, ts] : times) {
                std::vector<double> x;
                for (const auto & t : ts) { x.push_back(t[s]); }
                std::sort(x.begin(), x.end());
                v.push_back(x[x.size()/2]);
            }
            std::sort(v.begin(), v.end());
            mid[s] = v[v.size()/2];
            sum += mid[s];
        }
        hash h;
        h.add(hashes.data(), hashes.size()*sizeof(hashes[0]));
        all.add(&h.h, sizeof(h.h));
        std::sort(n_tokens.begin(), n_tokens.end());
        printf("%-28s %5zu %8zu |", set.c_str(), n_tokens.size(), n_tokens[n_tokens.size()/2]);
        for (double t : mid) {
            printf(" %8.3f", t);
        }
        printf(" %8.3f | %016" PRIx64 "\n", sum, h.h);
        fflush(stdout);
    }
    printf("ALL %016" PRIx64 "\n", all.h);
    fprintf(stderr, "%zu lists of penalties compared\n", n_penalties/2);

    llama_backend_free();
    return 0;
}
