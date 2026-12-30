#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

// A side word: another word for a place of the draft (1 is the first drafted word). The target gets it in a side row of the same batch, see
// LLAMA_ATTN_SCOPE_SIDE
struct common_speculative_side {
    int32_t     place;
    llama_token id;
};

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // set it to allow side words, only draft-dflash2 makes them
    std::vector<common_speculative_side> * result_side = nullptr;

    // rows that the batch of the target has besides id_last and the draft: 1 if a side word of the last step is read again
    int32_t n_again = 0;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// Call it after the draft was checked. If the target refused a drafted word and wrote a side word of the same place instead, the scores behind
// that word are there already: samples the next word from them and appends it to `accepted`. idxs: batch indices of the side words.
// Returns the index in `sides`, or -1.
//
// The odds stay exact for any choice of side words that does not look at the target: the word that the target writes does not depend on them,
// they only decide whether the next word, which is drawn from its own exact odds, comes now or with the next batch.
int32_t common_speculative_sample_side(common_sampler * smpl, llama_context * ctx_tgt, const llama_tokens & draft,
        const std::vector<common_speculative_side> & sides, const std::vector<int32_t> & idxs, llama_tokens & accepted);

// the target wrote the word of side row `row` of the last processed batch: the drafters read the features of that row too.
// The words that the target refused have to be removed from the memory of the draft context before
bool common_speculative_process_side(common_speculative * spec, const common_batch & batch, int32_t row);

// informs the speculative context that n_accepted tokens of the draft were accepted by the target model
// i_row is the row of the last processed batch that the next token follows: n_accepted, or one more if that batch
// replayed the accepted tokens and the token that the target took instead of the first refused one
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted, uint16_t i_row);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// the same state, but the copy is only queued: dst is complete after the next llama_synchronize() of the draft context
// returns the number of bytes, 0 if there is nothing to queue: use common_speculative_get_state(). dst = nullptr: only the size
size_t common_speculative_get_state_queued(common_speculative * spec, llama_seq_id seq_id, uint8_t * dst);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// steps of seq_id at each draft length since common_speculative_begin(), empty if the length does not adapt
std::string common_speculative_depth_str(const common_speculative * spec, llama_seq_id seq_id);

// Chooses between two draft lengths by the share of drafted tokens that were accepted lately.
//
// A longer draft pays off if the text is easy to guess. The break-even share follows from the expected tokens per unit of
// time at both lengths. The score sums up how far the accepted tokens are above or below that share, and stays in
// [0, SCORE_MAX]: the length changes only after the score has crossed the whole range, as a change is not free.
struct common_speculative_depth {
    common_speculative_depth(int32_t n_base, int32_t n_max);

    // length of the next draft
    int32_t n_draft() const { return is_long ? n_max : n_base; }

    // n_accepted of the n_checked tokens of a draft were accepted
    // a draft can be shorter than n_draft(), only the tokens that were really checked count
    void accept(int32_t n_accepted, int32_t n_checked);

private:
    int32_t n_base;
    int32_t n_max;

    // break-even share at each length
    double share_base = 0.0;
    double share_max  = 0.0;

    // start long: a short tool call is over before the length could change
    bool   is_long = true;
    double score;
};

// Chooses how many tokens of a DFlash-2 block go to the target: one of a few lengths, as each length needs a graph of its own.
//
// The draft model fills the whole block in one pass, a longer block costs nearly nothing. Dear are the columns of the target.
// A longer draft is taken if the tokens that it is expected to bring are worth its time. The expectation comes from the odds of the
// draft alone: the candidates of a block are a chain, where the odds of a place depend on the token before it.
//
// The target must keep its exact odds (rejection sampling), so a token must not decide whether it is sent itself: next() is asked before
// the token behind a length is drawn, and it only knows the odds of the block and the tokens drawn before.
struct common_speculative_lengths {
    // lengths: ascending, the last one is the full block. cost scales the price of a longer draft
    common_speculative_lengths(std::vector<int32_t> lengths, int32_t top_k, float cost = 1.0f);

    // probs: for each place of the block and each candidate of the place before it the odds of the candidates, [n_max][top_k][top_k].
    // The first place only uses candidate 0. sampled: the tokens are drawn from these odds, otherwise the best one is taken
    void set(const float * probs, bool sampled);

    // the first `n` tokens are drafted, the last one is candidate i_last of its place: how many tokens to draft in total, n = stop
    // reach: the chance that the target accepts all n tokens, see accept(). n_limit: no longer than this
    int32_t next(int32_t n, int32_t i_last, float reach, int32_t n_limit) const;

    // the expected chance that the target accepts the token at place i (from 0) after the candidate i_last of the place before
    float accept(int32_t i, int32_t i_last) const { return chance[(size_t) i*top_k + i_last]; }

    // the expected number of accepted tokens of the places n to `length` - 1, if all before were accepted
    float gain(int32_t n, int32_t i_last, int32_t length) const;

    // price of a draft in tokens, without the part that all drafts have
    float price(int32_t length) const;

    const std::vector<int32_t> lengths;

private:
    int32_t top_k;
    float   cost;

    std::vector<float> chance;  // [n_max][top_k]
    std::vector<std::vector<float>> gains; // [length][n_max][top_k]
};

// Chooses the side words of a draft: from the odds q of the draft and the words that were drawn, how likely does the target refuse the word
// of a place and write candidate k instead?
struct common_speculative_sides {
    struct side {
        float       value; // chance that the target writes it
        int32_t     place; // from 1
        llama_token id;
    };

    void clear();

    // the next place of the chain: its candidates with their odds, i_drawn is the one that is in the draft
    void add(const llama_token * ids, const float * q, int32_t n, int32_t i_drawn);

    // the chance that the target accepts all words so far
    float reach() const { return reach_all; }

    // moves the n most likely words to the front, returns the sum of their chances and the lowest one
    float best(int32_t n, float & lowest);

    std::vector<side> list;

private:
    int32_t n_places  = 0;
    float   reach_all = 1.0f;
};

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
