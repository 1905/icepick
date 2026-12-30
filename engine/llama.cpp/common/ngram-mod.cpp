#include "ngram-mod.h"

#include "../ggml/src/ggml-icepick.h"

#include <algorithm>
#include <cmath>

//
// common_ngram_mod
//

common_ngram_mod::common_ngram_mod(uint16_t n, size_t size) : n(n), used(0) {
    entries.resize(size);

    reset();
}

size_t common_ngram_mod::idx(const entry_t * tokens, uint32_t & check) const {
    // It changes the guesses, so the group sizes, so the last digits: the text can differ. Off until that is decided.
    static const bool use_check = icepick_on("ngram-check");

    uint64_t res = 0;

    for (size_t i = 0; i < n; ++i) {
        res = res*6364136223846793005ULL + tokens[i];
    }

    check = use_check ? (uint32_t) (res/entries.size()) : 0;

    return res % entries.size();
}

void common_ngram_mod::add(const entry_t * tokens) {
    uint32_t check;
    auto & e = entries[idx(tokens, check)];

    if (e.token == EMPTY) {
        used++;
    }

    e = { tokens[n], check };
}

common_ngram_mod::entry_t common_ngram_mod::get(const entry_t * tokens) const {
    uint32_t check;
    const auto & e = entries[idx(tokens, check)];

    return e.check == check ? e.token : EMPTY;
}

void common_ngram_mod::reset() {
    std::fill(entries.begin(), entries.end(), entry { EMPTY, 0 });
    used = 0;
}

size_t common_ngram_mod::get_n() const {
    return n;
}

size_t common_ngram_mod::get_used() const {
    return used;
}

size_t common_ngram_mod::size() const {
    return entries.size();
}

size_t common_ngram_mod::size_bytes() const {
    return entries.size() * sizeof(entries[0]);
}

//
// common_ngram_copy
//

// milliseconds of a step that checks n_rows rows, without the passes of the guesser that make a draft
//
// Qwen4-35B-A3B on an RTX 5090. Measured: 7.9, 9.1, 10.0, 11.4 and 13.4 ms with 2, 3, 4, 5 and 7 guesses, and about 24 ms
// with a copy of 64 tokens. A pass of the guesser takes 0.37 ms of that. All other row counts are interpolated.
static double step_ms(int32_t n_rows) {
    static constexpr struct { int32_t n_rows; double ms; } points[] = {
        { 3, 7.16 }, { 4, 7.99 }, { 5, 8.52 }, { 6, 9.55 }, { 8, 10.81 }, { 65, 24.0 },
    };
    static constexpr size_t n_points = sizeof(points)/sizeof(points[0]);

    size_t i = 1;
    while (i + 1 < n_points && points[i].n_rows < n_rows) {
        ++i;
    }
    const auto & a = points[i - 1];
    const auto & b = points[i];
    return a.ms + (b.ms - a.ms)*(n_rows - a.n_rows)/(b.n_rows - a.n_rows);
}

static constexpr double GUESS_PASS_MS = 0.37;

// The weights, sizes and first expectations were chosen in a simulation of real edits, reports, quotes and tool calls, see
// test-ngram-copy for a small one. A margin over the guesser made every text slower. Without one, the worst text was 0.2 %
// slower than without copies, with wide steps that take twice as long as in the table above.

// weight of the past after each step. A kind of copy that was refused has to stay off for long: with 0.98 a text that refuses all
// of them still got one in 9 steps, with 0.998 one in about 60
static constexpr double DECAY_COPY  = 0.998;
static constexpr double DECAY_GUESS = 0.95;

// lengths of the copies, few of them so that the graphs for their row counts stay allocated
static constexpr int32_t COPY_SIZES[] = { 4, 8, 16, 32 };

// kinds of copies: by the length of the match, and if the last copy came from about the same place
static constexpr int32_t KIND_MATCH[] = { 0, 5, 8, 16 }; // shortest match

// weight of the values that are expected without any copy of a kind
static constexpr double PRIOR_WEIGHT = 2.0;

struct copy_prior {
    double first;
    double next;
};
static constexpr copy_prior PRIORS[2][4] = {
    { { 0.40, 0.60 }, { 0.50, 0.70 }, { 0.60, 0.80 }, { 0.75, 0.85 } }, // from a new place
    { { 0.60, 0.80 }, { 0.70, 0.85 }, { 0.80, 0.90 }, { 0.85, 0.92 } }, // from the place of the last copy
};

static constexpr int32_t N_MATCH_MAX  = 32; // a longer match is not better
static constexpr int32_t N_CANDIDATES = 64; // places to compare
static constexpr int32_t N_NEAR       = 96; // tokens

common_ngram_copy::common_ngram_copy(int32_t n_match, int32_t n_max) :
    n_match(std::max(n_match, N_HASH)), n_max(n_max), head(1 << 16), kinds(2*4) {
    // expect a good guesser until it has shown what it gives
    guess_ms     = 4*(step_ms(5) + 4*GUESS_PASS_MS);
    guess_tokens = 0.42*guess_ms;
}

void common_ngram_copy::begin() {
    std::fill(head.begin(), head.end(), 0);
    prev.clear();
    i_source = 0;
    i_kind   = -1;
    n_copies = n_copied = n_copied_acc = 0;
}

static size_t copy_hash(int32_t a, int32_t b, int32_t c) {
    uint64_t h = (uint32_t) a;
    h = h*6364136223846793005ULL + (uint32_t) b;
    h = h*6364136223846793005ULL + (uint32_t) c;
    h = h*6364136223846793005ULL;
    return h >> 48;
}

void common_ngram_copy::index(const std::vector<int32_t> & text) {
    if (prev.size() > text.size()) {
        begin();
    }
    for (size_t i = prev.size(); i < text.size(); ++i) {
        prev.push_back(0);
        if (i + 1 >= (size_t) N_HASH) {
            auto & h = head[copy_hash(text[i - 2], text[i - 1], text[i])];
            prev[i] = h;
            h       = (int32_t) i + 1;
        }
    }
}

void common_ngram_copy::draft(const std::vector<int32_t> & text, int32_t last, int32_t n_max, std::vector<int32_t> & result) {
    result.clear();
    i_kind = -1;

    const int32_t n = (int32_t) text.size();
    index(text);
    if (n < n_match) {
        return;
    }

    // the longest match, and of equal ones the one next to the last copy, then the latest
    int32_t best_len  = 0;
    int32_t best_end  = 0; // position after the match
    bool    best_near = false;

    int32_t p = head[copy_hash(text[n - 2], text[n - 1], last)];
    for (int32_t i = 0; i < N_CANDIDATES && p > 0; ++i, p = prev[p - 1]) {
        if (text[p - 1] != last) {
            continue;
        }
        int32_t len = 1;
        while (len < N_MATCH_MAX && len < p && text[p - 1 - len] == text[n - len]) {
            ++len;
        }
        const bool near = i_source > 0 && std::abs(p - (int32_t) i_source) <= N_NEAR;
        if (len > best_len || (len == best_len && near && !best_near)) {
            best_len  = len;
            best_end  = p;
            best_near = near;
        }
    }
    if (best_len < n_match) {
        return;
    }

    int32_t k = 0;
    while (k + 1 < 4 && KIND_MATCH[k + 1] <= best_len) {
        ++k;
    }
    const auto & pr = PRIORS[best_near][k];
    const auto & kd = kinds[4*best_near + k];

    const double p_first = (PRIOR_WEIGHT*pr.first + kd.first[1])/(PRIOR_WEIGHT + kd.first[0] + kd.first[1]);
    const double p_next  = (PRIOR_WEIGHT*pr.next  + kd.next [1])/(PRIOR_WEIGHT + kd.next [0] + kd.next [1]);

    // tokens per millisecond
    double  best_speed = guess_tokens/guess_ms;
    int32_t best_size  = 0;
    for (const int32_t size : COPY_SIZES) {
        if (size > this->n_max || (n_max >= 0 && size > n_max)) {
            break;
        }
        const double speed = (1.0 + p_first*(1.0 - std::pow(p_next, size))/(1.0 - p_next))/step_ms(size + 1);
        if (speed > best_speed) {
            best_speed = speed;
            best_size  = size;
        }
    }
    if (best_size == 0) {
        return;
    }

    // the copy can run into its own beginning
    for (int32_t i = 0; i < best_size; ++i) {
        const int32_t j = best_end + i;
        result.push_back(j < n ? text[j] : j == n ? last : result[j - n - 1]);
    }
    i_kind   = 4*best_near + k;
    i_source = best_end;
}

void common_ngram_copy::accept(int32_t n_accepted, int32_t n_checked, bool is_copy) {
    for (auto & kd : kinds) {
        for (double * v : { kd.first, kd.next }) {
            v[0] *= DECAY_COPY;
            v[1] *= DECAY_COPY;
        }
    }

    advance(n_accepted + 1);

    if (!is_copy) {
        guess_tokens = DECAY_GUESS*guess_tokens + 1 + n_accepted;
        guess_ms     = DECAY_GUESS*guess_ms     + step_ms(n_checked + 1) + n_checked*GUESS_PASS_MS;
        return;
    }

    if (i_kind < 0 || n_checked <= 0) {
        return;
    }
    auto & kd = kinds[i_kind];
    kd.first[n_accepted > 0] += 1.0;
    if (n_accepted > 0) {
        kd.next[1] += n_accepted - 1;
        kd.next[0] += n_accepted < n_checked;
    }

    n_copies++;
    n_copied     += n_checked;
    n_copied_acc += n_accepted;
}

void common_ngram_copy::advance(int32_t n) {
    i_source += i_source > 0 ? n : 0;
}
