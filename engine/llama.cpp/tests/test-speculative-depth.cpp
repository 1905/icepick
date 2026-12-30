// The adaptive draft length of draft-mtp (--spec-draft-n-base): unit tests of the choice, the accounting of the MTP driver,
// and a simulation with the step times and the accepted shares measured with Qwen4-35B-A3B on an RTX 5090, where it has to
// get the speed of the better fixed length.

#include "common.h"
#include "speculative.h"
#include "tiny-qwen4exp.h"

#undef NDEBUG
#include <cstdlib>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

static int steps_until(common_speculative_depth & depth, int32_t n_draft, int32_t n_accepted) {
    for (int i = 0; i < 1000; ++i) {
        if (depth.n_draft() == n_draft) {
            return i;
        }
        depth.accept(std::min(n_accepted, depth.n_draft()), depth.n_draft());
    }
    return -1;
}

static void test_depth() {
    common_speculative_depth depth(2, 4);
    assert(depth.n_draft() == 4);

    // everything accepted: stays long
    assert(steps_until(depth, 2, 4) == -1);

    // nothing accepted: short, and it stays short
    const int n_down = steps_until(depth, 2, 0);
    assert(n_down >= 12 && n_down <= 15);
    assert(steps_until(depth, 4, 0) == -1);
    assert(steps_until(depth, 4, 1) == -1);

    // everything accepted: long again
    const int n_up = steps_until(depth, 4, 4);
    assert(n_up >= 12 && n_up <= 20);

    // one bad step does not change the length, one good step does not either
    depth.accept(0, 4);
    assert(depth.n_draft() == 4);

    // drafts that were cut to one token: nothing was refused, so the length stays
    for (int i = 0; i < 100; ++i) {
        depth.accept(1, 1);
    }
    assert(depth.n_draft() == 4);

    // no token was checked: no change at all
    common_speculative_depth a(2, 4);
    common_speculative_depth b(2, 4);
    for (int i = 0; i < 100; ++i) {
        a.accept(0, 0);
    }
    assert(steps_until(a, 2, 1) == steps_until(b, 2, 1));
}

// the driver must choose the length from its own drafts only, and count each of them once
static void test_driver(llama_model * model) {
    constexpr int N_SEQ   = 2;
    constexpr int N_NGRAM = 8;

    common_params params;
    params.n_ctx             = 512;
    params.n_batch           = 256;
    params.n_ubatch          = 256;
    params.n_parallel        = N_SEQ;
    params.cpuparams.n_threads       = 2;
    params.cpuparams_batch.n_threads = 2;
    params.speculative.types             = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
    params.speculative.draft.n_max       = 4;
    params.speculative.draft.n_base      = 2;
    params.speculative.ngram_mod.n_match = 16;
    params.speculative.ngram_mod.n_min   = N_NGRAM;
    params.speculative.ngram_mod.n_max   = N_NGRAM;

    llama_context_ptr ctx(llama_init_from_model(model, common_context_params_to_llama(params)));
    assert(ctx);
    common_params params_dft = common_base_params_to_speculative(params);
    auto dft = common_speculative_init_from_params(params_dft, model, ctx.get());
    llama_context * ctx_dft = dft->context();
    assert(ctx_dft);
    params.speculative.draft.ctx_tgt = ctx.get();
    params.speculative.draft.ctx_dft = ctx_dft;
    common_speculative_ptr spec(common_speculative_init(params.speculative, N_SEQ));
    assert(spec);

    auto * mem_tgt = llama_get_memory(ctx.get());
    auto * mem_dft = llama_get_memory(ctx_dft);

    std::mt19937 gen(7);
    const auto rnd = [&](int a, int b) { return a + (int) (gen() % (uint32_t) (b - a + 1)); };
    const auto random_tokens = [&](int n) {
        llama_tokens res(n);
        for (auto & t : res) {
            t = rnd(0, N_VOC - 1);
        }
        return res;
    };

    // a text that the n-gram matcher knows
    const llama_tokens known = random_tokens(100);

    struct sequence {
        common_speculative_depth depth = { 2, 4 }; // the reference
        int n_steps[2] = { 0, 0 };
        int n_changes  = 0;

        // expected share of accepted tokens, so that both lengths are used
        int p_accept = 50;

        llama_pos    p = 0;
        llama_tokens prompt;
        llama_tokens draft;
        bool is_ngram = false;
        int  budget   = 0;
        common_prompt_checkpoint ckpt;
    };
    std::vector<sequence> seqs(N_SEQ);

    common_batch batch(ctx.get());
    const auto decode = [&]() {
        const bool ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec.get(), batch);
        assert(ok);
    };
    const auto start = [&](llama_seq_id id) {
        auto & sq = seqs[id];
        llama_memory_seq_rm(mem_tgt, id, -1, -1);
        llama_memory_seq_rm(mem_dft, id, -1, -1);
        batch.clear();
        for (sq.p = 0; sq.p < (llama_pos) known.size(); ++sq.p) {
            batch.add(known[sq.p], sq.p, id, false);
        }
        decode();
        common_speculative_begin(spec.get(), id, known);
        sq.n_steps[0] = sq.n_steps[1] = sq.n_changes = 0;
    };
    for (llama_seq_id id = 0; id < N_SEQ; ++id) {
        start(id);
    }

    int n_seen[2] = { 0, 0 };
    int n_ngram   = 0;
    int n_replay  = 0;
    int n_cancel  = 0;
    int n_cut     = 0;

    for (int step = 0; step < 300; ++step) {
        for (llama_seq_id id = 0; id < N_SEQ; ++id) {
            auto & sq = seqs[id];
            if (step % 40 == 0) {
                sq.p_accept = sq.p_accept < 70 ? 95 : 40;
            }
            // the random weights overflow on a long text
            if (sq.p > 230) {
                start(id);
            }
            sq.is_ngram = rnd(0, 9) == 0;
            sq.budget   = !sq.is_ngram && rnd(0, 4) == 0 ? rnd(1, 3) : 100;
            sq.prompt   = sq.is_ngram ? llama_tokens(known.begin() + 40, known.begin() + 60) : random_tokens(20);
            sq.draft.clear();

            auto & dp = common_speculative_get_draft_params(spec.get(), id);
            dp = {};
            dp.drafting = true;
            dp.n_max    = sq.budget;
            dp.pos0     = sq.p;
            dp.id_last  = sq.is_ngram ? known[60] : rnd(0, N_VOC - 1);
            dp.prompt   = &sq.prompt;
            dp.result   = &sq.draft;

            sq.ckpt.clear();
            sq.ckpt.update_pos(sq.p, llama_memory_seq_pos_min(mem_tgt, id), llama_memory_seq_pos_max(mem_tgt, id));
            sq.ckpt.update_tgt(ctx.get(), id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        common_speculative_draft(spec.get());

        batch.clear();
        for (llama_seq_id id = 0; id < N_SEQ; ++id) {
            auto & sq = seqs[id];
            const int n_draft = (int) sq.draft.size();
            assert(n_draft == (sq.is_ngram ? N_NGRAM : std::min(sq.depth.n_draft(), sq.budget)));

            llama_memory_seq_rm(mem_dft, id, sq.p, -1);
            for (int i = 0; i <= n_draft; ++i) {
                batch.add(i == 0 ? 1 : sq.draft[i - 1], sq.p + i, id, true);
            }
        }
        decode();

        for (llama_seq_id id = 0; id < N_SEQ; ++id) {
            auto & sq = seqs[id];

            // a cancelled request: this draft is never accepted, and a new request starts
            if (rnd(0, 39) == 0) {
                n_cancel++;
                start(id);
                continue;
            }

            const int n_draft = (int) sq.draft.size();
            int n_accepted = 0;
            while (n_accepted < n_draft && rnd(1, 100) <= sq.p_accept) {
                n_accepted++;
            }
            if (sq.is_ngram) {
                // the matcher forgets the text after a few bad drafts
                n_accepted = std::max(n_accepted, 2);
            }

            // as the server without a rollback window: restore, and decode the accepted tokens and the one of the target
            const bool replay = n_accepted < n_draft;
            if (replay) {
                const bool restored = sq.ckpt.load_tgt(ctx.get(), id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                assert(restored);
                llama_memory_seq_rm(mem_tgt, id, sq.p, -1);
                llama_memory_seq_rm(mem_dft, id, sq.p, -1);
                batch.clear();
                for (int i = 0; i <= n_accepted + 1; ++i) {
                    batch.add(i == 0 ? 1 : i <= n_accepted ? sq.draft[i - 1] : 2, sq.p + i, id, true);
                }
                decode();
                n_replay++;
            }
            common_speculative_accept(spec.get(), id, n_accepted, n_accepted + replay);
            sq.p += n_accepted + 1 + replay;

            if (sq.is_ngram) {
                n_ngram++;
                continue;
            }
            const int32_t n_length = sq.depth.n_draft();
            n_cut += n_draft < n_length;
            sq.n_steps[n_length == 4]++;
            n_seen[n_length == 4]++;
            sq.depth.accept(n_accepted, n_draft);
            sq.n_changes += sq.depth.n_draft() != n_length;

            const std::string expected = string_format("%d steps with 2 tokens, %d with 4, %d changes", sq.n_steps[0], sq.n_steps[1], sq.n_changes);
            assert(common_speculative_depth_str(spec.get(), id) == expected);
        }
    }

    printf("driver: %d drafts of 2 and %d of 4 tokens, %d cut by the budget, %d n-gram drafts, %d replays, %d cancelled\n",
            n_seen[0], n_seen[1], n_cut, n_ngram, n_replay, n_cancel);
    assert(n_seen[0] > 100 && n_seen[1] > 100 && n_cut > 20 && n_ngram > 20 && n_replay > 50 && n_cancel > 5);

    // off, or not usable: always n_max
    for (const auto & [n_base, n_min] : std::vector<std::pair<int32_t, int32_t>> { { 0, 0 }, { 4, 0 }, { 5, 0 }, { 2, 3 } }) {
        spec.reset();
        params.speculative.types        = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        params.speculative.draft.n_base = n_base;
        params.speculative.draft.n_min  = n_min;
        spec.reset(common_speculative_init(params.speculative, N_SEQ));
        assert(common_speculative_depth_str(spec.get(), 0).empty());
        start(0);
        for (int i = 0; i < 30; ++i) {
            seqs[0].draft.clear();
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp = {};
            dp.drafting = true;
            dp.pos0     = seqs[0].p;
            dp.id_last  = 1;
            dp.prompt   = &seqs[0].prompt;
            dp.result   = &seqs[0].draft;
            common_speculative_draft(spec.get());
            assert(seqs[0].draft.size() == 4);
            llama_memory_seq_rm(mem_dft, 0, seqs[0].p, -1);
            batch.clear();
            batch.add(1, seqs[0].p++, 0, true);
            decode();
            common_speculative_accept(spec.get(), 0, 0, 0);
        }
    }
}

// the MTP cache after a text must not depend on the text before, or on a draft that was taken back
static void test_state(llama_model * model) {
    common_params params;
    params.n_ctx      = 256;
    params.n_batch    = 64;
    params.n_ubatch   = 64;
    params.n_parallel = 1;
    params.cpuparams.n_threads       = 2;
    params.cpuparams_batch.n_threads = 2;
    params.speculative.types       = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max = 4;

    llama_context_ptr ctx(llama_init_from_model(model, common_context_params_to_llama(params)));
    common_params params_dft = common_base_params_to_speculative(params);
    auto dft = common_speculative_init_from_params(params_dft, model, ctx.get());
    params.speculative.draft.ctx_tgt = ctx.get();
    params.speculative.draft.ctx_dft = dft->context();
    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    assert(spec);

    const auto decode = [&](int pos, int n, int seed) {
        common_batch batch(ctx.get());
        for (int i = 0; i < n; ++i) {
            batch.add((seed + 7*(pos + i)) % N_VOC, pos + i, 0, true);
        }
        const bool ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec.get(), batch);
        assert(ok);
    };
    const auto clear = [&]() {
        llama_memory_seq_rm(llama_get_memory(ctx.get()),     0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(dft->context()), 0, -1, -1);
    };
    const auto state = [&]() {
        std::vector<uint8_t> data(llama_state_seq_get_size(dft->context(), 0));
        llama_state_seq_get_data(dft->context(), data.data(), data.size(), 0);
        return data;
    };

    decode(0, 20, 1);
    decode(20, 4, 1);
    const auto expected = state();

    clear();
    decode(0, 20, 5);
    clear();
    decode(0, 20, 1);

    // a refused draft: restore the target and the stored row, as the server does
    common_prompt_checkpoint ckpt;
    ckpt.update_pos(20, llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0), llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0));
    ckpt.update_tgt(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    const bool saved = common_speculative_get_state(spec.get(), 0, ckpt.data_spec);
    assert(saved);
    decode(20, 9, 3);
    const bool restored = ckpt.load_tgt(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    assert(restored);
    llama_memory_seq_rm(llama_get_memory(ctx.get()),      0, 20, -1);
    llama_memory_seq_rm(llama_get_memory(dft->context()), 0, 20, -1);
    common_speculative_set_state(spec.get(), 0, ckpt.data_spec);
    decode(20, 4, 1);

    const auto got = state();
    size_t n_diff = got.size() != expected.size();
    for (size_t i = 0; i < std::min(got.size(), expected.size()); ++i) {
        n_diff += got[i] != expected[i];
    }
    printf("state: %zu of %zu bytes of the MTP cache differ after another text and a refused draft\n", n_diff, expected.size());
    fflush(stdout);
    assert(n_diff == 0);
}

struct text_kind {
    // probability that the first token of a draft is accepted, and the factor from each token to the next
    // fitted to the accepted share at 2 and at 4 tokens
    double p;
    double decay;
};

static constexpr text_kind PROSE  = { 0.659, 0.922 }; // 0.53, 0.35
static constexpr text_kind CHAT   = { 0.698, 0.866 }; // 0.56, 0.36
static constexpr text_kind REVIEW = { 0.842, 0.983 }; // 0.77, 0.64
static constexpr text_kind CODE   = { 0.942, 0.967 }; // 0.90, 0.80
static constexpr text_kind TOOL   = { 0.825, 1.035 }; // 0.76, 0.68, from 320 and 373 tokens per second

static double step_ms(int32_t n_draft) {
    return n_draft == 2 ? 7.9 : 10.0;
}

struct segment {
    text_kind kind;
    int       n_tokens;
};

struct sim_result {
    double speed;     // tokens per second
    double changes;   // per request
    double reaction;  // mean steps in the first segment of another kind until the length fits, if it got there
};

struct rng_t {
    std::mt19937 gen;
    // std::uniform_real_distribution differs between standard libraries
    double operator()() { return gen()/4294967296.0; }
};

// n_fixed: 0 = adaptive, -1 = the better length for each segment, without the cost of a change
// burst: the acceptance swings around its mean, with 8 steps for a swing
static sim_result simulate(const std::vector<segment> & request, int n_requests, int32_t n_fixed, double burst, double change_ms) {
    rng_t rnd { std::mt19937(1) };
    common_speculative_depth depth(2, 4);

    double ms         = 0.0;
    double n_tokens   = 0.0;
    int    n_changes  = 0;
    double n_reaction = 0.0;
    int    n_reached  = 0;
    double swing      = 1.0;

    for (int r = 0; r < n_requests; ++r) {
        // the first step after a prompt builds its graph anyway
        int32_t n_last = 0;

        for (size_t s = 0; s < request.size(); ++s) {
            const auto & kind = request[s].kind;

            const auto speed = [&](int32_t n_draft) {
                double sum = 1.0;
                double reach = 1.0;
                double p = kind.p;
                for (int32_t i = 0; i < n_draft; ++i, p *= kind.decay) {
                    reach *= p;
                    sum   += reach;
                }
                return sum/step_ms(n_draft);
            };
            const int32_t n_best = speed(4) > speed(2) ? 4 : 2;

            int  n_steps = 0;
            bool reached = false;
            for (int left = request[s].n_tokens; left > 0; ++n_steps) {
                const int32_t n_draft = n_fixed > 0 ? n_fixed : n_fixed < 0 ? n_best : depth.n_draft();
                if (s == 1 && !reached && n_draft == n_best) {
                    reached = true;
                    n_reaction += n_steps;
                    n_reached++;
                }
                if (n_last != 0 && n_draft != n_last && n_fixed == 0) {
                    ms += change_ms;
                    n_changes++;
                }
                n_last = n_draft;

                if (rnd() < 1.0/8.0) {
                    swing = rnd() < 0.5 ? 1.0 : -1.0;
                }
                double  p = kind.p + swing*burst*(1.0 - kind.p);
                int32_t n_accepted = 0;
                while (n_accepted < n_draft && rnd() < p) {
                    n_accepted++;
                    p *= kind.decay;
                }
                if (n_fixed == 0) {
                    depth.accept(n_accepted, n_draft);
                }

                const int n_new = std::min(n_accepted + 1, left);
                left     -= n_new;
                n_tokens += n_new;
                ms       += step_ms(n_draft);
            }
        }
    }

    return { 1000.0*n_tokens/ms, (double) n_changes/n_requests, n_reached ? n_reaction/n_reached : 0.0 };
}

static bool test_simulation() {
    struct scenario {
        std::string          name;
        std::vector<segment> request;
        double min_of_best;  // of the better fixed length
    };
    const std::vector<scenario> scenarios = {
        { "prose, 300 tokens",             { { PROSE, 300 } },                                0.990 },
        { "chat, 300 tokens",              { { CHAT, 300 } },                                 0.990 },
        { "code, 500 tokens",              { { CODE, 500 } },                                 0.995 },
        { "SQL review, 400 tokens",        { { REVIEW, 400 } },                               0.990 },
        { "tool call, 35 tokens",          { { TOOL, 35 } },                                  0.990 },
        { "prose 150, code 300, prose 150", { { PROSE, 150 }, { CODE, 300 }, { PROSE, 150 } }, 1.000 },
        { "prose 600, code 600, prose 600", { { PROSE, 600 }, { CODE, 600 }, { PROSE, 600 } }, 1.020 },
        { "code 300, prose 300",           { { CODE, 300 }, { PROSE, 300 } },                 1.000 },
        { "prose 40, code 300",            { { PROSE, 40 }, { CODE, 300 } },                  0.980 },
        { "prose 60, tool call 35",        { { PROSE, 60 }, { TOOL, 35 } },                   0.980 },
        { "prose 30, tool call 120",       { { PROSE, 30 }, { TOOL, 120 } },                  0.975 },
    };

    bool ok = true;
    // 0 ms: the graphs of both lengths are ready
    // 14 ms: measured, one step that launches each job alone and one that captures the CUDA graph again
    for (const double change_ms : { 0.0, 14.0 }) {
        for (const double burst : { 0.0, 0.35 }) {
            printf("\n%s acceptance, a change costs %.0f ms, tokens per second\n", burst > 0.0 ? "bursty" : "steady", change_ms);
            printf("%-31s %8s %8s %8s %9s %8s %8s %8s\n", "", "fixed 2", "fixed 4", "possible", "adaptive", "vs best", "changes", "reaction");
            for (const auto & sc : scenarios) {
                constexpr int n_requests = 1000;
                const auto fixed_2  = simulate(sc.request, n_requests,  2, burst, change_ms);
                const auto fixed_4  = simulate(sc.request, n_requests,  4, burst, change_ms);
                const auto possible = simulate(sc.request, n_requests, -1, burst, change_ms);
                const auto adaptive = simulate(sc.request, n_requests,  0, burst, change_ms);

                const double of_best = adaptive.speed/std::max(fixed_2.speed, fixed_4.speed);
                // a burst looks like another kind of text for a while
                const bool good = of_best >= sc.min_of_best - (burst > 0.0 ? 0.01 : 0.0);
                ok = ok && good;

                printf("%-31s %8.1f %8.1f %8.1f %9.1f %+7.1f%% %8.2f %8.1f%s\n", sc.name.c_str(), fixed_2.speed, fixed_4.speed,
                        possible.speed, adaptive.speed, 100.0*(of_best - 1.0), adaptive.changes, adaptive.reaction, good ? "" : "  FAIL");
            }
        }
    }
    return ok;
}

// the length may change once at the start, and then only when the text does
static bool test_flips() {
    constexpr int n_runs = 1000;

    const auto run = [](rng_t & rnd, common_speculative_depth & depth, const text_kind & kind, double burst, double & swing, int n_tokens) {
        int n_changes = 0;
        for (int left = n_tokens; left > 0;) {
            if (rnd() < 1.0/8.0) {
                swing = rnd() < 0.5 ? 1.0 : -1.0;
            }
            const int32_t n_draft = depth.n_draft();
            double  p = kind.p + swing*burst*(1.0 - kind.p);
            int32_t n_accepted = 0;
            while (n_accepted < n_draft && rnd() < p) {
                n_accepted++;
                p *= kind.decay;
            }
            depth.accept(n_accepted, n_draft);
            n_changes += depth.n_draft() != n_draft;
            left -= n_accepted + 1;
        }
        return n_changes;
    };

    bool ok = true;
    for (const double burst : { 0.0, 0.35 }) {
        printf("\n%s acceptance, answers with 1000 tokens that change the length more often than needed\n", burst > 0.0 ? "bursty" : "steady");
        const std::vector<std::pair<const char *, text_kind>> kinds = {
            { "0.53 kept", PROSE }, { "0.56 kept", CHAT }, { "0.77 kept", REVIEW }, { "0.90 kept", CODE },
        };
        for (const auto & [name, kind] : kinds) {
            rng_t  rnd { std::mt19937(5) };
            double swing = 1.0;
            int    n_bad = 0;
            for (int r = 0; r < n_runs; ++r) {
                common_speculative_depth depth(2, 4);
                n_bad += run(rnd, depth, kind, burst, swing, 1000) > (kind.p < 0.75 ? 1 : 0);
            }
            // with bursts the text itself is easier or harder for a while
            const bool good = n_bad <= (burst > 0.0 ? 0.30 : 0.03)*n_runs;
            ok = ok && good;
            printf("%-31s %7.1f%%%s\n", name, 100.0*n_bad/n_runs, good ? "" : "  FAIL");
        }

        rng_t  rnd { std::mt19937(9) };
        double swing     = 1.0;
        int    n_changes = 0;
        int    n_most    = 0;
        for (int r = 0; r < n_runs; ++r) {
            common_speculative_depth depth(2, 4);
            int n = 0;
            for (int s = 0; s < 10; ++s) {
                n += run(rnd, depth, s % 2 ? CODE : PROSE, burst, swing, 300);
            }
            n_changes += n;
            n_most = std::max(n_most, n);
        }
        const bool good = n_changes <= 10.2*n_runs && n_most <= 14;
        ok = ok && good;
        printf("%-31s %7.2f changes on average, %d at most%s\n", "prose and code, 10 x 300 tokens", (double) n_changes/n_runs, n_most, good ? "" : "  FAIL");
    }
    return ok;
}

int main() {
    setenv("ICEPICK_ON", "ngram-check,mtp-state", 1); // both are off by default
    test_depth();

    if (!test_simulation() || !test_flips()) {
        fprintf(stderr, "the adaptive length is too slow or changes too often\n");
        return 1;
    }

    common_init();
    llama_backend_init();
    {
        llama_model_ptr model = tiny_qwen4exp_model();
        assert(model);
        test_driver(model.get());
    test_state(model.get());
    }
    llama_backend_free();

    printf("\nOK\n");
    return 0;
}
