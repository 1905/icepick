// The length of a draft of draft-dflash2 (--spec-draft-n-base) must not change what the target writes: the tokens keep the exact odds of
// the target. A small Muse and a small DFlash-2 draft with random weights write short texts on the CPU, with the calls of the server.
// Then the target alone reads each text again, and every token is compared with the odds that it had at its place.
//
//   test-draft-length [texts] [seed] [setting, or files: only write the two models]
//
// For each place j of a step, sum(1(token = v) - p(v)) has the mean 0 and the known covariance sum(diag(p) - p p^T), whatever happened
// before that place. This gives one chi-square value for each group of tokens. A length that depends on the token that was drawn at the
// same place breaks it: the setting "wrong" does that on purpose and has to fail.
//
// The settings with "side" also check side words, other words for a place of the draft in rows of their own (common_speculative_side). If the
// target writes one of them, the next word comes from the scores of that row. "wrong side" takes it from the row of the refused word.

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

static constexpr int N_VOC    = 12;
static constexpr int TOP_K    = 12;  // candidates of the draft for each place
static constexpr int N_EMBD   = 160; // at least TOP_K*(TOP_K + 1)
static constexpr int N_HEAD   = 4;
static constexpr int N_FF     = 64;
static constexpr int N_LAYER  = 2;
static constexpr int N_BLOCK  = 16;
static constexpr int N_WRITE  = 26;  // tokens of a text
static constexpr int N_PROMPT = 5;

struct gguf_writer {
    ggml_context_ptr ctx { ggml_init({ 32u << 20, nullptr, false }) };
    gguf_context_ptr meta { gguf_init_empty() };
    std::mt19937     rng;
    std::string      arch;

    gguf_writer(const std::string & arch, uint32_t seed, uint32_t n_window = 128, uint32_t n_ctx = 256) : rng(seed), arch(arch) {
        gguf_set_val_str(meta.get(), "general.architecture", arch.c_str());
        const std::vector<std::string> pieces = { "<unk>", "<s>", "</s>", "<0x0A>", "a", "b", "c", "d", "e", "f", "g", "h" };
        assert(pieces.size() == N_VOC);
        std::vector<const char *> list;
        for (const auto & piece : pieces) {
            list.push_back(piece.c_str());
        }
        const std::vector<float> scores(N_VOC, 0.0f);
        std::vector<int32_t> types(N_VOC, LLAMA_TOKEN_TYPE_NORMAL);
        types[0] = LLAMA_TOKEN_TYPE_UNKNOWN;
        types[1] = types[2] = LLAMA_TOKEN_TYPE_CONTROL;
        types[3] = LLAMA_TOKEN_TYPE_BYTE;
        gguf_set_val_str (meta.get(), "tokenizer.ggml.model", "llama");
        gguf_set_arr_str (meta.get(), "tokenizer.ggml.tokens", list.data(), N_VOC);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), N_VOC);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), N_VOC);
        gguf_set_val_u32 (meta.get(), "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32 (meta.get(), "tokenizer.ggml.eos_token_id", 2);
        gguf_set_val_u32 (meta.get(), "tokenizer.ggml.mask_token_id", 0);
        u32("vocab_size",             N_VOC);
        u32("context_length",         n_ctx);
        u32("embedding_length",       N_EMBD);
        u32("block_count",            N_LAYER);
        u32("feed_forward_length",    N_FF);
        u32("attention.head_count",   N_HEAD);
        u32("attention.key_length",   16);
        u32("attention.value_length", 16);
        u32("attention.sliding_window", n_window);
        f32("attention.layer_norm_rms_epsilon", 1e-5f);
        f32("rope.freq_base", 10000.0f);
    }

    std::string key(const char * k) const { return arch + "." + k; }
    void u32(const char * k, uint32_t v) { gguf_set_val_u32(meta.get(), key(k).c_str(), v); }
    void f32(const char * k, float v)    { gguf_set_val_f32(meta.get(), key(k).c_str(), v); }

    void add(const std::string & name, std::vector<int64_t> ne, float mean, float dev) {
        std::normal_distribution<float> dist(mean, dev);
        ggml_tensor * t = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            ((float *) t->data)[i] = dist(rng);
        }
        gguf_add_tensor(meta.get(), t);
    }

    void add_layer(int il, int n_head_kv) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const float dev = 1.0f/std::sqrt((float) N_EMBD);
        add(b + "attn_norm.weight",   { N_EMBD },              1.0f, 0.1f);
        add(b + "ffn_norm.weight",    { N_EMBD },              1.0f, 0.1f);
        add(b + "attn_q_norm.weight", { 16 },                  1.0f, 0.1f);
        add(b + "attn_k_norm.weight", { 16 },                  1.0f, 0.1f);
        add(b + "attn_q.weight",      { N_EMBD, 16*N_HEAD },   0.0f, dev);
        add(b + "attn_k.weight",      { N_EMBD, 16*n_head_kv }, 0.0f, dev);
        add(b + "attn_v.weight",      { N_EMBD, 16*n_head_kv }, 0.0f, dev);
        add(b + "attn_output.weight", { 16*N_HEAD, N_EMBD },   0.0f, 0.15f);
        add(b + "ffn_gate.weight",    { N_EMBD, N_FF },        0.0f, dev);
        add(b + "ffn_up.weight",      { N_EMBD, N_FF },        0.0f, dev);
        add(b + "ffn_down.weight",    { N_FF, N_EMBD },        0.0f, 0.15f);
    }

    std::string write(const char * name) {
        const auto path = std::filesystem::temp_directory_path() / (std::string(name) + "-" + std::to_string(std::random_device{}()) + ".gguf");
        assert(gguf_write_to_file(meta.get(), path.string().c_str(), false));
        return path.string();
    }
};

static std::string write_target(uint32_t n_window = 128, uint32_t n_ctx = 256) {
    gguf_writer w("muse-glimmer", 11, n_window, n_ctx);
    const bool window[N_LAYER] = { true, false };
    gguf_set_arr_data(w.meta.get(), "muse-glimmer.attention.sliding_window_pattern", GGUF_TYPE_BOOL, window, N_LAYER);
    w.u32("attention.head_count_kv", 1);
    w.f32("final_logit_softcapping", 20.0f);
    w.f32("logit_scale", 1.0f);
    w.add("token_embd.weight",  { N_EMBD, N_VOC }, 0.0f, 1.0f);
    w.add("output.weight",      { N_EMBD, N_VOC }, 0.0f, 0.16f); // scores with a deviation of 2
    w.add("output_norm.weight", { N_EMBD },        1.0f, 0.1f);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        w.add_layer(il, 1);
        w.add(b + "attn_gate.weight",           { N_EMBD, 16*N_HEAD }, 0.0f, 0.08f);
        w.add(b + "post_attention_norm.weight", { N_EMBD },            1.0f, 0.1f);
        w.add(b + "post_ffw_norm.weight",       { N_EMBD },            1.0f, 0.1f);
    }
    return w.write("muse-small");
}

static std::string write_draft(uint32_t n_ctx = 256) {
    gguf_writer w("dflash", 12, 128, n_ctx);
    const bool    window[N_LAYER] = { true, true };
    const int32_t layers[N_LAYER] = { 0, 1 };
    gguf_set_arr_data(w.meta.get(), "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, window, N_LAYER);
    gguf_set_arr_data(w.meta.get(), "dflash.target_layers", GGUF_TYPE_INT32, layers, N_LAYER);
    gguf_set_val_bool(w.meta.get(), "dflash.attention.causal", false);
    w.u32("attention.head_count_kv", 2);
    w.u32("block_size",       N_BLOCK);
    w.u32("conv_kernel_size", 2);
    w.u32("conv_group_size",  16);
    w.u32("selector_rank",    8);
    w.u32("selector_top_k",   TOP_K);
    w.add("selector_hidden.weight",      { N_EMBD, 8 },              0.0f, 0.08f);
    w.add("selector_predecessor.weight", { 8, N_VOC },               0.0f, 0.5f);
    w.add("selector_successor.weight",   { 8, N_VOC },               0.0f, 0.5f);
    w.add("fc.weight",                   { N_EMBD*N_LAYER, N_EMBD }, 0.0f, 0.06f);
    w.add("enc.output_norm.weight",      { N_EMBD },                 1.0f, 0.1f);
    w.add("output_norm.weight",          { N_EMBD },                 1.0f, 0.1f);
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        w.add_layer(il, 2);
        for (const char * side : { "attn", "ffn" }) {
            w.add(b + side + "_conv_base",        { N_EMBD, 2, 2 },            0.5f, 0.1f);
            w.add(b + side + "_conv_proj.weight", { N_EMBD, 2*2*(N_EMBD/16) }, 0.0f, 0.02f);
        }
    }
    return w.write("muse-small-draft");
}

// chance of a chi-square value of at least x with df degrees of freedom (upper regularized gamma function)
static double chi2_tail(double x, double df) {
    const double a = 0.5*df;
    x *= 0.5;
    if (x <= 0.0) {
        return 1.0;
    }
    const double lead = a*std::log(x) - x - std::lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0/a;
        double sum  = term;
        for (int n = 1; n < 10000 && term > 1e-16*sum; ++n) {
            term *= x/(a + n);
            sum  += term;
        }
        return std::max(0.0, 1.0 - sum*std::exp(lead));
    }
    double b = x + 1.0 - a;
    double c = 1e300;
    double d = 1.0/b;
    double h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i*(i - a);
        b += 2.0;
        d = 1.0/(an*d + b);
        c = b + an/c;
        h *= d*c;
        if (std::fabs(d*c - 1.0) < 1e-15) {
            break;
        }
    }
    return std::exp(lead)*h;
}

// sum of (1(token = v) - p(v)) over the tokens of a group, and its covariance
struct group {
    int64_t n = 0;
    double diff[N_VOC] = {};
    double cov[N_VOC][N_VOC] = {};

    void add(llama_token id, const std::vector<double> & p) {
        n++;
        for (int a = 0; a < N_VOC; ++a) {
            diff[a] += (a == id) - p[a];
            for (int b = 0; b < N_VOC; ++b) {
                cov[a][b] += (a == b ? p[a] : 0.0) - p[a]*p[b];
            }
        }
    }

    // the last word follows from the others
    double chance(double * chi2 = nullptr) const {
        const int m = N_VOC - 1;
        double l[N_VOC][N_VOC] = {};
        double y[N_VOC] = {};
        double sum = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                double v = cov[i][j];
                for (int k = 0; k < j; ++k) {
                    v -= l[i][k]*l[j][k];
                }
                if (i == j) {
                    assert(v > 0.0);
                    l[i][i] = std::sqrt(v);
                } else {
                    l[i][j] = v/l[j][j];
                }
            }
            double v = diff[i];
            for (int k = 0; k < i; ++k) {
                v -= l[i][k]*y[k];
            }
            y[i] = v/l[i][i];
            sum += y[i]*y[i];
        }
        if (chi2) {
            *chi2 = sum;
        }
        return chi2_tail(sum, m);
    }
};

struct setting {
    std::string name;
    int   n_max;
    int   n_base;
    float temp;
    float cost;  // scales the price of a longer draft: chosen so that the small models use all lengths
    bool  wrong; // the draft is cut before its 8th token if that token is not the best one of the draft: the length depends on the drawn token
    bool  side       = false; // allow side words
    bool  wrong_side = false; // the word behind a side word is drawn from the row of the refused word
    bool  lists      = false; // the sampler gets only the best words of each row from the device, see llama_set_pick_top()
};

struct totals {
    int64_t n_steps     = 0;
    std::map<int, int64_t> n_len; // steps by the length of the draft
    int64_t n_accepted  = 0;
    int64_t n_drafted   = 0;
    int64_t n_side      = 0; // steps with side words
    int64_t n_taken     = 0; // side words that the target wrote
    double  worst       = 1.0;
    int     n_groups    = 0;
    uint64_t hash       = 14695981039346656037ull; // of all tokens of all texts
    int64_t n_lists     = 0; // lists of the device that the sampler used
    int64_t n_lists_side = 0; // for the row of a side word
    int64_t n_no_list   = 0; // rows with a list whose order was not unique
};

static totals run(const setting & cfg, llama_model * model, const std::string & path_dft, int n_texts, uint32_t seed) {
    common_params params;
    params.n_ctx      = 256;
    params.n_batch    = 64;
    params.n_ubatch   = 64;
    params.n_parallel = 1;
    params.cpuparams.n_threads       = 1;
    params.cpuparams_batch.n_threads = 1;
    params.n_gpu_layers = 0;
    params.warmup = false;
    params.speculative.types               = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.speculative.draft.mparams.path  = path_dft;
    params.speculative.draft.n_max         = cfg.n_max;
    params.speculative.draft.n_base        = cfg.n_base;
    params.speculative.draft.length_cost   = cfg.cost;
    params.speculative.draft.probabilistic = true;
    params.speculative.draft.n_gpu_layers  = 0;
    params.speculative.draft.cpuparams.n_threads       = 1;
    params.speculative.draft.cpuparams_batch.n_threads = 1;

    llama_context_ptr ctx(llama_init_from_model(model, common_context_params_to_llama(params)));
    llama_context_ptr ctx_check(llama_init_from_model(model, common_context_params_to_llama(params)));
    assert(ctx && ctx_check);
    common_params params_dft = common_base_params_to_speculative(params);
    auto dft = common_speculative_init_from_params(params_dft, model, ctx.get());
    llama_context * ctx_dft = dft->context();
    assert(ctx_dft);
    params.speculative.draft.ctx_tgt = ctx.get();
    params.speculative.draft.ctx_dft = ctx_dft;
    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    assert(spec);

    common_params_sampling sampling;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.top_k    = 11; // one word less than the draft may use
    sampling.temp     = cfg.temp;
    sampling.no_perf  = true;
    common_sampler_ptr smpl_check(common_sampler_init(model, sampling));

    if (cfg.lists) {
        assert(llama_set_pick_top(ctx.get(), 16, sampling.top_k + 1));
        llama_set_pick_lazy(ctx.get(), true); // as the server does it
    }

    auto * mem     = llama_get_memory(ctx.get());
    auto * mem_dft = llama_get_memory(ctx_dft);
    common_batch batch(ctx.get());
    common_batch batch_check(ctx_check.get());

    const auto decode = [&]() {
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        assert(common_speculative_process(spec.get(), batch));
    };

    totals sum;
    std::map<std::string, group> groups;
    std::mt19937 gen(seed);
    for (int text = 0; text < n_texts; ++text) {
        llama_memory_clear(mem, true);
        llama_memory_clear(mem_dft, true);

        llama_tokens tokens(N_PROMPT);
        for (auto & t : tokens) {
            t = (llama_token) (gen() % N_VOC);
        }
        sampling.seed = gen();
        common_sampler_ptr smpl(common_sampler_init(model, sampling));

        batch.clear();
        for (int i = 0; i < N_PROMPT; ++i) {
            batch.add(tokens[i], i, 0, i == N_PROMPT - 1);
        }
        decode();
        common_speculative_begin(spec.get(), 0, tokens);

        // where each token comes from: its place in the step and the length of the draft. -1: from the row of a side word
        struct origin { int place; int len; };
        std::vector<origin> from(N_PROMPT, { 0, 0 });
        bool again = false; // the token before the last one is a side word, which the memory does not have

        const llama_token first = common_sampler_sample(smpl.get(), ctx.get(), N_PROMPT - 1);
        common_sampler_accept(smpl.get(), first, true);
        tokens.push_back(first);
        from.push_back({ 0, 0 });
        bool is_first = true;

        while ((int) tokens.size() < N_PROMPT + N_WRITE) {
            const llama_pos pos0 = (llama_pos) tokens.size() - 1; // the last token is not in the memory yet
            llama_tokens draft;
            std::vector<std::vector<llama_token_data>> draft_q;
            const llama_tokens prompt(tokens.begin(), tokens.end() - 1);
            common_speculative_get_draft_params(spec.get(), 0) = {
                /* .drafting = */ true,
                /* .n_max    = */ 64,
                /* .pos0     = */ pos0,
                /* .id_last  = */ tokens.back(),
                /* .prompt   = */ &prompt,
                /* .result   = */ &draft,
                /* .result_q = */ &draft_q,
                /* .temp     = */ sampling.temp,
                /* .seed     = */ sampling.seed,
            };
            std::vector<common_speculative_side> sides;
            common_speculative_get_draft_params(spec.get(), 0).result_side = cfg.side ? &sides : nullptr;
            common_speculative_get_draft_params(spec.get(), 0).n_again     = again ? 1 : 0;
            common_speculative_draft(spec.get());
            llama_memory_seq_rm(mem_dft, 0, again ? pos0 - 1 : pos0, -1);
            // batches of 5, 8 or 16 rows, or of all with one length
            const int n_rows = (int) (again + 1 + draft.size() + sides.size());
            assert(cfg.n_base == 0 || n_rows == 5 || n_rows == 8 || n_rows == 16);
            assert(sides.empty() || n_rows == 8);
            assert(!draft.empty() && draft.size() == draft_q.size());
            // the first word must not wait for a long draft
            assert(!is_first || cfg.n_base == 0 || (int) draft.size() <= cfg.n_base);
            is_first = false;

            if (cfg.wrong && draft.size() > 7) {
                const auto best = std::max_element(draft_q[7].begin(), draft_q[7].end(), [](const auto & a, const auto & b) { return a.p < b.p; });
                if (best->id != draft[7]) {
                    draft.resize(7);
                    draft_q.resize(7);
                }
            }

            batch.clear();
            std::vector<int> idxs;
            std::vector<int> idxs_side;
            if (again) {
                batch.add(tokens[tokens.size() - 2], pos0 - 1, 0, true);
            }
            idxs.push_back(batch.add(tokens.back(), pos0, 0, true));
            for (size_t i = 0; i < draft.size(); ++i) {
                idxs.push_back(batch.add(draft[i], pos0 + 1 + (llama_pos) i, 0, true));
            }
            for (const auto & side : sides) {
                assert(side.place >= 1 && side.place <= (int) draft.size() && side.id != draft[side.place - 1]);
                idxs_side.push_back(batch.add(side.id, pos0 + side.place, 0, true));
                batch.tokens.back().attn_scope = LLAMA_ATTN_SCOPE_SIDE;
            }
            decode();
            auto got = common_sampler_sample_and_accept_n_rejection(smpl.get(), ctx.get(), idxs, draft, draft_q);
            const int n_accepted = (int) got.size() - 1;
            common_speculative_accept(spec.get(), 0, (uint16_t) n_accepted, (uint16_t) n_accepted);
            if (cfg.wrong_side) {
                std::fill(idxs_side.begin(), idxs_side.end(), idxs[std::min(got.size(), draft.size())]);
            }
            const int64_t n_lists = common_sampler_get_top_stats(smpl.get()).n_used;
            const int i_side = common_speculative_sample_side(smpl.get(), ctx.get(), draft, sides, idxs_side, got);
            sum.n_lists_side += common_sampler_get_top_stats(smpl.get()).n_used - n_lists;
            again = i_side >= 0;
            llama_memory_seq_rm(mem,     0, pos0 + 1 + n_accepted, -1);
            llama_memory_seq_rm(mem_dft, 0, pos0 + 1 + n_accepted, -1);
            if (again) {
                assert(common_speculative_process_side(spec.get(), batch, batch.size() - (int) sides.size() + i_side));
                sum.n_taken++;
            }
            sum.n_side += !sides.empty();

            const int len = (int) draft.size();
            sum.n_steps++;
            sum.n_len[len]++;
            sum.n_accepted += n_accepted;
            sum.n_drafted  += (int64_t) draft.size();
            for (size_t i = 0; i < got.size(); ++i) {
                tokens.push_back(got[i]);
                from.push_back({ (int) i + 1, again && i + 1 == got.size() ? -1 : len });
            }
        }

        for (const llama_token t : tokens) {
            sum.hash = (sum.hash ^ (uint64_t) t)*1099511628211ull;
        }
        sum.n_lists   += common_sampler_get_top_stats(smpl.get()).n_used;
        sum.n_no_list += common_sampler_get_top_stats(smpl.get()).n_none;

        // the target reads the text again without drafts. The tokens behind the limit belong to a complete step too, so all count
        llama_memory_clear(llama_get_memory(ctx_check.get()), true);
        batch_check.clear();
        for (size_t i = 0; i < tokens.size(); ++i) {
            batch_check.add(tokens[i], (llama_pos) i, 0, true);
        }
        assert(llama_process(ctx_check.get(), LLAMA_PROCESS_TYPE_DECODE, batch_check.get()) == 0);
        for (size_t i = N_PROMPT; i < tokens.size(); ++i) {
            common_sampler_sample(smpl_check.get(), ctx_check.get(), (int) i - 1);
            const auto * cur_p = common_sampler_get_candidates(smpl_check.get(), false);
            std::vector<double> p(N_VOC, 0.0);
            double total = 0.0;
            for (size_t k = 0; k < cur_p->size; ++k) {
                p[cur_p->data[k].id] = cur_p->data[k].p;
                total += cur_p->data[k].p;
            }
            for (auto & v : p) {
                v /= total;
            }
            assert(p[tokens[i]] > 0.0 || cfg.wrong_side); // the wrong row can have a word that the right one does not have
            const auto & o = from[i];
            groups["all"].add(tokens[i], p);
            if (o.len < 0) {
                groups["side row"].add(tokens[i], p);
                groups[string_format("side row, place %02d", o.place)].add(tokens[i], p);
                groups[string_format("side row, place %02d after %02d", o.place, tokens[i - 1])].add(tokens[i], p);
                continue;
            }
            groups[string_format("place %02d", o.place)].add(tokens[i], p);
            groups[string_format("place %02d after %02d", o.place, tokens[i - 1])].add(tokens[i], p);
            groups[string_format("word %02d", (int) i - N_PROMPT)].add(tokens[i], p);
            // A length is known before the token behind it is drawn, but the tokens before may have decided about it. So only the
            // places from the last question on may be sorted by the length: 5 and more with 4 tokens, 8 and more with 7 and 15
            if (!cfg.wrong && !cfg.side && o.place > (o.len == 4 ? 4 : 7)) {
                groups[string_format("place %02d of %02d", o.place, o.len)].add(tokens[i], p);
            }
        }
    }

    // many groups: the smallest chance of n is compared with limit/n
    double worst = 1.0;
    std::string worst_name;
    int n_used = 0;
    for (const auto & [name, g] : groups) {
        if (g.n < 200) {
            continue;
        }
        double chi2 = 0.0;
        const double c = g.chance(&chi2);
        n_used++;
        if (c < worst) {
            worst      = c;
            worst_name = name;
        }
        if (n_texts > 0 && name.find("after") == std::string::npos && name.find("word") == std::string::npos) {
            printf("  %-18s %9lld tokens, chi-square %7.2f for %d, chance %.4f\n", name.c_str(), (long long) g.n, chi2, N_VOC - 1, c);
        }
    }
    sum.worst    = std::min(1.0, worst*n_used);
    sum.n_groups = n_used;
    std::string shares;
    for (const auto & [len, n] : sum.n_len) {
        shares += string_format("%s%d: %.0f %%", shares.empty() ? "" : ", ", len, 100.0*n/sum.n_steps);
    }
    printf("%s: %d texts, %lld steps (%s), %.2f of %.2f drafted tokens accepted, %.0f %% of the steps with side words, %lld taken, "
            "smallest chance %.2e (%s) of %d groups, corrected %.4g\n",
            cfg.name.c_str(), n_texts, (long long) sum.n_steps, shares.c_str(), (double) sum.n_accepted/sum.n_steps,
            (double) sum.n_drafted/sum.n_steps, 100.0*sum.n_side/sum.n_steps, (long long) sum.n_taken, worst, worst_name.c_str(), n_used, sum.worst);
    fflush(stdout);
    return sum;
}

// the expected gain against all chains of tokens one by one, and the choice against its definition
static void test_lengths() {
    constexpr int n_max = 7;
    constexpr int top_k = 3;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    for (const bool sampled : { true, false }) {
        for (int round = 0; round < 50; ++round) {
            common_speculative_lengths lengths({ 2, 4, 7 }, top_k, 0.2f);
            std::vector<float> q(n_max*top_k*top_k);
            for (size_t row = 0; row < q.size(); row += top_k) {
                float sum = 0.0f;
                const float sharp = 1.0f + 8.0f*uni(rng);
                for (int k = 0; k < top_k; ++k) {
                    sum += q[row + k] = std::pow(uni(rng) + 1e-3f, sharp);
                }
                for (int k = 0; k < top_k; ++k) {
                    q[row + k] /= sum;
                }
            }
            lengths.set(q.data(), sampled);
            const auto at = [&](int i, int before, int k) { return q[(i*top_k + before)*top_k + k]; };
            const auto best = [&](int i, int before) { return (int) (std::max_element(&q[(i*top_k + before)*top_k], &q[(i*top_k + before)*top_k] + top_k) - &q[(i*top_k + before)*top_k]); };
            // all chains: chance of the chain so far, chance that the target took it so far
            const std::function<double(int, int, int)> gain = [&](int i, int before, int length) -> double {
                if (i == length) {
                    return 0.0;
                }
                double behind = 0.0;
                for (int k = 0; k < top_k; ++k) {
                    behind += (sampled ? at(i, before, k) : k == best(i, before))*gain(i + 1, k, length);
                }
                return lengths.accept(i, before)*(1.0 + behind);
            };
            for (int before = 0; before < top_k; ++before) {
                for (const auto & [n, length] : std::vector<std::pair<int, int>>{ { 2, 4 }, { 2, 7 }, { 4, 7 } }) {
                    assert(std::fabs(gain(n, before, length) - lengths.gain(n, before, length)) < 1e-4);
                }
                for (const float reach : { 0.0f, 0.01f, 0.1f, 0.5f, 1.0f }) {
                    const auto worth = [&](int n, int length) { return reach*lengths.gain(n, before, length) > 0.2f*0.025f*(length - n) + 1e-7f; };
                    assert(lengths.next(4, before, reach, 7) == (worth(4, 7) ? 7 : 4));
                    assert(lengths.next(2, before, reach, 7) == (worth(2, 4) || worth(2, 7) ? 4 : 2));
                    assert(lengths.next(2, before, reach, 4) == (worth(2, 4) ? 4 : 2));
                    assert(lengths.next(4, before, reach, 4) == 4);
                    assert(lengths.next(7, before, reach, 7) == 7);
                }
            }
        }
    }

    // a draft that is sure goes on to the end, one that guesses stops at once
    common_speculative_lengths lengths({ 4, 7, 15 }, 2);
    std::vector<float> q(15*2*2, 0.5f);
    lengths.set(q.data(), true);
    assert(lengths.next(4, 0, std::pow(lengths.accept(0, 0), 4), 15) == 4);
    for (size_t row = 0; row < q.size(); row += 2) {
        q[row]     = 0.9999f;
        q[row + 1] = 0.0001f;
    }
    lengths.set(q.data(), true);
    assert(lengths.next(4, 0, 0.95f, 15) == 7 && lengths.next(7, 0, 0.9f, 15) == 15 && lengths.next(7, 0, 0.9f, 7) == 7);
}

// Side rows: their scores are those of a plain read, the other rows do not notice them, and nothing of them is left in the cache.
// Two contexts read the same text, one of them with side rows in most of the batches, until the window cache has gone round
static void test_side_rows() {
    const std::string path = write_target(/*n_window =*/ 40, /*n_ctx =*/ 1024);
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices = cpu;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    assert(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 1024;
    cp.n_batch   = 64;
    cp.n_ubatch  = 64;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr with (llama_init_from_model(model.get(), cp));
    llama_context_ptr plain(llama_init_from_model(model.get(), cp));
    assert(with && plain && llama_supports_side_rows(with.get()));
    auto * mem_with  = llama_get_memory(with.get());
    auto * mem_plain = llama_get_memory(plain.get());

    std::mt19937 rng(7);
    const auto token = [&]() { return (llama_token) (rng() % N_VOC); };
    double worst = 0.0, far = 1e9;
    const auto distance = [&](const float * a, const float * b) {
        double d = 0.0;
        for (int v = 0; v < N_VOC; ++v) {
            d = std::max(d, (double) std::fabs(a[v] - b[v]));
        }
        return d;
    };
    int n_side = 0;
    for (llama_pos pos = 0; pos < 900;) {
        const int n_chain = 1 + (int) (rng() % 6);
        common_batch batch(with.get());
        common_batch batch_plain(plain.get());
        for (int i = 0; i < n_chain; ++i) {
            const llama_token id = token();
            batch.add(id, pos + i, 0, true);
            batch_plain.add(id, pos + i, 0, true);
        }
        std::vector<int> places;
        for (int k = n_chain > 1 ? (int) (rng() % 4) : 0; k > 0; --k) {
            places.push_back(1 + (int) (rng() % (n_chain - 1 + (int) (rng() % 2)))); // also the place behind the last row
            llama_token id = token();
            while (places.back() < n_chain && id == batch.tokens[places.back()].id) {
                id = token();
            }
            batch.add(id, pos + places.back(), 0, true);
            batch.tokens.back().attn_scope = LLAMA_ATTN_SCOPE_SIDE;
        }
        assert(llama_process(with.get(),  LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        // the plain reads of the side words first: each one alone behind the tokens before its place
        for (size_t k = 0; k < places.size(); ++k) {
            common_batch one(plain.get());
            for (int i = 0; i < places[k]; ++i) {
                one.add(batch.tokens[i].id, pos + i, 0, false);
            }
            one.add(batch.tokens[n_chain + k].id, pos + places[k], 0, true);
            assert(llama_process(plain.get(), LLAMA_PROCESS_TYPE_DECODE, one.get()) == 0);
            const float * scores = llama_get_logits_ith(plain.get(), places[k]);
            worst = std::max(worst, distance(llama_get_logits_ith(with.get(), n_chain + (int) k), scores));
            // the row of the other word for this place is really another one
            if (places[k] < n_chain) {
                far = std::min(far, distance(llama_get_logits_ith(with.get(), places[k]), scores));
            }
            assert(llama_memory_seq_rm(mem_plain, 0, pos, -1));
            n_side++;
        }
        assert(llama_process(plain.get(), LLAMA_PROCESS_TYPE_DECODE, batch_plain.get()) == 0);
        for (int i = 0; i < n_chain; ++i) {
            worst = std::max(worst, distance(llama_get_logits_ith(with.get(), i), llama_get_logits_ith(plain.get(), i)));
        }
        // some tokens of the chain are refused
        const int n_keep = 1 + (int) (rng() % n_chain);
        assert(llama_memory_seq_rm(mem_with,  0, pos + n_keep, -1));
        assert(llama_memory_seq_rm(mem_plain, 0, pos + n_keep, -1));
        pos += n_keep;
        assert(llama_memory_seq_pos_max(mem_with, 0) == pos - 1 && llama_memory_seq_pos_min(mem_with, 0) == llama_memory_seq_pos_min(mem_plain, 0));
        assert(llama_state_seq_get_size(with.get(), 0) == llama_state_seq_get_size(plain.get(), 0));
    }
    printf("side rows: %d, largest difference to a plain read %.2e, smallest one between two words of a place %.2e\n", n_side, worst, far);
    assert(n_side > 200 && worst < 1e-3 && far > 10.0*worst);

    // what does not fit is refused, and the context can go on
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    const llama_pos next = llama_memory_seq_pos_max(mem_with, 0) + 1;
    const auto refused = [&](const std::vector<std::pair<llama_pos, bool>> & rows) {
        common_batch batch(with.get());
        for (const auto & [p, side] : rows) {
            batch.add(5, next + p, 0, true);
            batch.tokens.back().attn_scope = side ? LLAMA_ATTN_SCOPE_SIDE : 0;
        }
        return llama_process(with.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0;
    };
    assert(refused({ { 0, true } }));                                  // alone
    assert(refused({ { 0, false }, { 0, true } }));                    // the first place
    assert(refused({ { 0, false }, { 1, false }, { 3, true } }));      // a gap
    assert(refused({ { 0, false }, { 1, true }, { 1, false } }));      // not the last rows
    assert(!refused({ { 0, false }, { 1, false }, { 1, true }, { 2, true } }));
    std::filesystem::remove(path);
}

// the choice of the side words against its definition
static void test_sides() {
    common_speculative_sides sides;
    const llama_token ids[4] = { 7, 8, 9, 10 };
    const float q1[4] = { 0.5f, 0.3f, 0.15f, 0.05f };
    sides.add(ids, q1, 4, 1); // the second best word was drawn
    const float accepted = 0.87f*std::pow(0.3f, 0.45f);
    assert(std::fabs(sides.reach() - accepted) < 1e-6 && sides.list.size() == 3);
    float lowest = 0.0f;
    const float sum = sides.best(3, lowest);
    assert(sides.list[0].id == 7 && sides.list[1].id == 9 && sides.list[2].id == 10 && sides.list[0].place == 1);
    assert(std::fabs(sum - 0.8f*(1.0f - accepted)) < 1e-5 && lowest == sides.list[2].value);
    const float q2[4] = { 0.9999f, 0.0001f, 0.0f, 0.0f };
    sides.add(ids, q2, 4, 0); // a sure word: its place needs no side word
    sides.best(3, lowest);
    assert(sides.list.size() == 4 && sides.list[0].place == 1 && sides.list[1].place == 1 && sides.list[2].place == 1);
    assert(sides.best(5, lowest) == 0.0f);
    sides.clear();
    assert(sides.list.empty() && sides.reach() == 1.0f);
}

int main(int argc, char ** argv) {
    const int         n_texts = argc > 1 ? atoi(argv[1]) : 1500;
    const uint32_t    seed    = argc > 2 ? (uint32_t) atoi(argv[2]) : 1;
    const std::string only    = argc > 3 ? argv[3] : "";

    common_log_set_verbosity_thold(-1);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    test_lengths();
    test_sides();
    test_side_rows();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    const bool        files    = only == "files"; // keeps the two models, for llama-server
    const std::string path_tgt = files ? write_target(40, 4096) : write_target();
    const std::string path_dft = files ? write_draft(4096)      : write_draft();
    if (files) {
        printf("%s %s\n", path_tgt.c_str(), path_dft.c_str());
        return 0;
    }
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices = cpu;
    llama_model_ptr model(llama_model_load_from_file(path_tgt.c_str(), mp));
    assert(model);

    std::vector<setting> settings = {
        { "always 7",       7, 0, 8.0f, 1.0f,   false },
        { "always 15",     15, 0, 8.0f, 1.0f,   false },
        { "rule 7 or 15",  15, 7, 4.0f, 5.4e-5f, false },
        { "rule 4 or 7",   15, 7, 2.0f, 0.03f,   false },
        { "rule, cold",    15, 7, 1.0f, 0.0015f, false },
        { "wrong",         15, 0, 8.0f, 1.0f,   true  },
        { "side words",    15, 7, 0.5f, 0.0005f, false, true },
        { "side, dear",    15, 7, 0.7f, 5.0f,    false, true },
        { "side, warm",    15, 7, 2.0f, 0.03f,   false, true },
        { "wrong side",    15, 7, 1.0f, 0.03f,   false, true, true },
    };
    if (float temp, cost; sscanf(only.c_str(), "try:%f:%f", &temp, &cost) == 2) { // to look for other values
        settings = { { only, 15, 7, temp, cost, false } };
    }
    if (float temp, cost; sscanf(only.c_str(), "try-side:%f:%f", &temp, &cost) == 2) {
        settings = { { only, 15, 7, temp, cost, false, true } };
    }
    bool ok = true;
    for (const auto & cfg : settings) {
        if (!only.empty() && cfg.name != only) {
            continue;
        }
        const totals t = run(cfg, model.get(), path_dft, cfg.wrong ? 3*n_texts : n_texts, seed);
        bool good = cfg.wrong || cfg.wrong_side ? t.worst < 1e-6 : t.worst > 1e-3;
        if (cfg.side) {
            good = good && t.n_side > t.n_steps/4 && t.n_taken > t.n_steps/20;
        } else if (cfg.n_base > 0) {
            // a rule that always takes the same length would prove nothing
            int64_t most = 0;
            for (const auto & [len, n] : t.n_len) {
                good = good && (len == 4 || len == 7 || len == 15);
                most = std::max(most, n);
            }
            good = good && most < 0.9*t.n_steps;
        }
        if (cfg.side && !cfg.wrong_side) {
            // the same texts if the device picks the best words of each row and the host never sees the other scores, also for the row of a side word
            setting with = cfg;
            with.name += ", lists";
            with.lists = true;
            const totals u = run(with, model.get(), path_dft, n_texts, seed);
            const bool same = u.hash == t.hash && u.n_steps == t.n_steps && u.n_taken == t.n_taken;
            printf("%s: %s texts, %lld lists used, %lld for the word behind a side word, %lld without a unique order\n", with.name.c_str(), same ? "the same" : "OTHER",
                    (long long) u.n_lists, (long long) u.n_lists_side, (long long) u.n_no_list);
            good = good && same && t.n_lists == 0 && u.n_lists > u.n_steps && u.n_lists_side + u.n_no_list >= u.n_taken;
        }
        if (!good) {
            printf("FAILED: %s\n", cfg.name.c_str());
        }
        ok = ok && good;
    }
    std::filesystem::remove(path_tgt);
    std::filesystem::remove(path_dft);
    printf(ok ? "OK\n" : "NOT OK\n");
    return ok ? 0 : 1;
}
