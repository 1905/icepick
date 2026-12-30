#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

//
// common_ngram_mod
// ref: https://github.com/ggml-org/llama.cpp/pull/19164
//

// basic n-gram hasher
struct common_ngram_mod {
    using entry_t = int32_t;

    static constexpr entry_t EMPTY = -1;

    common_ngram_mod(uint16_t n, size_t size);

    void    add(const entry_t * tokens);
    entry_t get(const entry_t * tokens) const; // return -1 if not found

    void reset();

    size_t get_n()    const;
    size_t get_used() const;

    size_t size()       const;
    size_t size_bytes() const;

private:
    struct entry {
        entry_t  token;
        uint32_t check; // the part of the hash that idx does not hold, so that another ngram with the same place is noticed
    };

    // place and check value of an ngram
    size_t idx(const entry_t * tokens, uint32_t & check) const;

    size_t n; // ngram size to hash

    size_t used;

    std::vector<entry> entries;
};

//
// common_ngram_copy
//

// Drafts from matches that are too short for common_ngram_mod: finds an earlier place in the text of the sequence that ends
// with the same tokens, and copies what followed there.
//
// The tokens are compared, so a match is always real, but the text after a short match often goes another way. A cost rule
// decides for each step: a copy must give more tokens per millisecond than the guesser that runs otherwise. It expects what
// copies of the same kind and the guesser gave lately.
struct common_ngram_copy {
    common_ngram_copy(int32_t n_match, int32_t n_max);

    // the text starts anew, what is known about the copies and the guesser stays
    void begin();

    // copy up to n_max tokens (< 0: no limit) that follow after text and last, or nothing if the guesser is the better choice
    // the text may only grow between two calls, or begin() must be called
    void draft(const std::vector<int32_t> & text, int32_t last, int32_t n_max, std::vector<int32_t> & result);

    // n_accepted of the n_checked tokens of a draft were accepted, is_copy: the last draft of this, otherwise one of the guesser
    void accept(int32_t n_accepted, int32_t n_checked, bool is_copy);

    // the text grew by n tokens in another way
    void advance(int32_t n);

    // since begin()
    int32_t n_copies     = 0;
    int32_t n_copied     = 0;
    int32_t n_copied_acc = 0;

private:
    static constexpr int32_t N_HASH = 3; // tokens in a key of the index

    // copies of a kind: chance of the first token, and of each token after an accepted one
    struct kind {
        double first[2] = { 0.0, 0.0 }; // refused, accepted
        double next [2] = { 0.0, 0.0 };
    };

    void index(const std::vector<int32_t> & text);

    int32_t n_match;
    int32_t n_max;

    std::vector<int32_t> head; // last end position + 1 of each key, 0 if none
    std::vector<int32_t> prev; // the same for the position before, for each position of the text

    size_t  i_source = 0;  // where the text of the last copy goes on
    int32_t i_kind   = -1; // of the last copy

    std::vector<kind> kinds;

    double guess_tokens;
    double guess_ms;
};
