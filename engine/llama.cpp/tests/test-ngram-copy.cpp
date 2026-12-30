// The table of ngram-mod, and its short copies (--spec-ngram-mod-n-short): the search against a plain one, the cost rule, and a simulation
// of an edit, quotes and prose, where no text may get slower and copied text has to get faster.

#include "ngram-mod.h"
#include "speculative.h"

#undef NDEBUG
#include <cstdlib>
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

using tokens = std::vector<int32_t>;

// what the last draft may be: the tokens after a longest match (up to 32 tokens) that ends with last
static bool is_copy_of_longest(const tokens & text, int32_t last, int32_t n_match, const tokens & draft) {
    tokens all = text;
    all.push_back(last);
    const int32_t n = (int32_t) all.size();

    const auto match = [&](int32_t end) {
        int32_t len = 0;
        while (len < 32 && len < end && all[end - 1 - len] == all[n - 1 - len]) {
            ++len;
        }
        return len;
    };
    int32_t longest = 0;
    for (int32_t end = 1; end < n; ++end) {
        longest = std::max(longest, match(end));
    }
    if (longest < n_match) {
        return draft.empty();
    }
    for (int32_t end = 1; end < n; ++end) {
        tokens grown = all;
        for (size_t i = 0; i < draft.size(); ++i) {
            grown.push_back(grown[end + i]);
        }
        if (match(end) == longest && std::equal(draft.begin(), draft.end(), grown.begin() + n)) {
            return true;
        }
    }
    return false;
}

// ngrams that share a place in the table must not get the token of each other
static void test_table() {
    std::mt19937 gen(9);
    tokens text(20000);
    for (auto & t : text) {
        t = gen() % 50000;
    }
    common_ngram_mod mod(24, 4096);
    int n_found = 0;
    int n_wrong = 0;
    for (size_t i = 0; i + 24 < text.size(); ++i) {
        mod.add(text.data() + i);
    }
    for (size_t i = 0; i + 24 < text.size(); ++i) {
        const int32_t token = mod.get(text.data() + i);
        n_found += token == text[i + 24];
        n_wrong += token != text[i + 24] && token != common_ngram_mod::EMPTY;
    }
    printf("table: %zu ngrams in %zu places, %d found, %d wrong\n", text.size() - 24, mod.size(), n_found, n_wrong);
    fflush(stdout);
    assert(n_found > 3500 && n_wrong == 0);
}

static void test_search() {
    std::mt19937 gen(3);
    int n_drafts = 0;
    int n_none   = 0;
    for (int run = 0; run < 60; ++run) {
        // few different tokens and repeated pieces, so that there are matches of all lengths. Not more than 64 places for a key
        const int n_voc = 5 + run % 20;
        tokens text;
        common_ngram_copy copy(4, 16);
        while (text.size() < 250) {
            const int32_t n_new = 1 + gen() % 12;
            const size_t  from  = text.size() > 40 && gen() % 2 ? gen() % (text.size() - 20) : 0;
            for (int32_t i = 0; i < n_new; ++i) {
                text.push_back(from > 0 ? text[from + i] : (int32_t) (gen() % n_voc));
            }
            // often the token that also followed in the repeated piece
            const int32_t last  = from > 0 && gen() % 4 ? text[from + n_new] : (int32_t) (gen() % n_voc);
            const int32_t n_max = gen() % 4 ? -1 : (int32_t) (gen() % 20);

            // a guesser that never helps, so that the rule takes the copies
            copy.accept(0, 4, false);

            tokens draft;
            copy.draft(text, last, n_max, draft);
            assert(n_max < 0 || (int32_t) draft.size() <= n_max);
            assert(draft.size() <= 16);
            if (draft.empty()) {
                n_none++;
            } else {
                n_drafts++;
                assert(is_copy_of_longest(text, last, 4, draft));
                copy.accept((int32_t) draft.size(), (int32_t) draft.size(), true);
            }
        }
        // a new and shorter text without begin()
        tokens draft;
        copy.draft({ 1, 2 }, 3, -1, draft);
        assert(draft.empty());
    }
    printf("search: %d copies, %d times none\n", n_drafts, n_none);
    fflush(stdout);
    assert(n_drafts > 200 && n_none > 200);
}

static void test_rule() {
    // 200 different tokens, then the first 20 again
    tokens text;
    for (int i = 0; i < 220; ++i) {
        text.push_back(i % 200);
    }
    tokens draft;

    // a long match and a poor guesser: copy
    common_ngram_copy copy(4, 16);
    for (int i = 0; i < 20; ++i) {
        copy.accept(1, 2, false);
    }
    copy.draft(text, 20, -1, draft);
    assert(draft.size() == 16 && draft[0] == 21 && draft[15] == 36);

    // no room, and room for a few tokens only
    copy.draft(text, 20, 3, draft);
    assert(draft.empty());
    copy.draft(text, 20, 9, draft);
    assert(draft.size() == 8);

    // copies that are always refused, with a guesser as for prose: only a few are tried, but never none
    int n_tried[2] = { 0, 0 };
    for (int i = 0; i < 1000; ++i) {
        copy.draft(text, 20, -1, draft);
        const bool is_copy = !draft.empty();
        copy.accept(is_copy ? 0 : 1, is_copy ? (int32_t) draft.size() : 2, is_copy);
        n_tried[i >= 500] += is_copy;
    }
    printf("rule: of 500 copies that would be refused %d are tried, then %d of 500\n", n_tried[0], n_tried[1]);
    fflush(stdout);
    assert(n_tried[0] > 0 && n_tried[0] < 25 && n_tried[1] > 0 && n_tried[1] < 20);

    // a guesser that gets all of its tokens is better than a short match
    common_ngram_copy other(4, 16);
    for (int i = 0; i < 50; ++i) {
        other.accept(4, 4, false);
    }
    text.resize(204);
    other.draft(text, 4, -1, draft);
    assert(draft.empty());
}

static const char * CODE = R"(
static bool parse_line(const std::string & line, entry & out) {
    const size_t pos = line.find('=');
    if (pos == std::string::npos) {
        return false;
    }
    out.key   = trim(line.substr(0, pos));
    out.value = trim(line.substr(pos + 1));
    return !out.key.empty();
}

static bool load_file(const std::string & path, std::vector<entry> & entries) {
    std::ifstream file(path);
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path.c_str());
        return false;
    }
    std::string line;
    int n_line = 0;
    while (std::getline(file, line)) {
        n_line++;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        entry cur;
        if (!parse_line(line, cur)) {
            fprintf(stderr, "%s:%d: expected key = value\n", path.c_str(), n_line);
            return false;
        }
        entries.push_back(cur);
    }
    return true;
}

static const entry * find_entry(const std::vector<entry> & entries, const std::string & key) {
    for (const auto & cur : entries) {
        if (cur.key == key) {
            return &cur;
        }
    }
    return nullptr;
}
)";

static const char * PROSE = R"(
The harbour town had two clocks, and they never agreed. The one on the church ran slow in winter, when the oil in its bearings
grew thick, and the one above the fish market was set each morning by a man who trusted his own stomach more than the sun.
Visitors missed their boats because of this, and the captains learned to wait. A young engineer once offered to repair both of
them for nothing. The council thanked her, discussed the matter for an evening, and declined. If the clocks were right, someone
said, nobody would have a reason to ask a stranger for the time. She laughed, stayed for another week, and wrote down what she
heard. Most of the stories began with a missed boat. Years later a railway line reached the coast and brought exact hours with
it. People now walked faster along the quay, but in the evening they still looked up twice, first at the church, then at the
market, and took the time that suited them better. The engineer came back as an old woman and found her notes in the library.
Under the last line somebody had added a remark in pencil: both clocks stopped on the same day, and it took us a month to notice.
)";

// words and single characters as tokens
static tokens tokenize(const std::string & text) {
    static std::map<std::string, int32_t> ids;
    tokens res;
    for (size_t i = 0; i < text.size();) {
        size_t n = 1;
        while (std::isalnum((unsigned char) text[i]) && i + n < text.size() && std::isalnum((unsigned char) text[i + n])) {
            ++n;
        }
        const std::string word = text.substr(i, n);
        i += n;
        if (word != " ") {
            res.push_back(ids.emplace(word, (int32_t) ids.size()).first->second);
        }
    }
    return res;
}

static std::string replace_all(std::string s, const std::string & a, const std::string & b) {
    for (size_t pos = 0; (pos = s.find(a, pos)) != std::string::npos; pos += b.size()) {
        s.replace(pos, a.size(), b);
    }
    return s;
}

struct sim_result {
    double speed = 0.0; // tokens per second
    int    n_copies = 0;
};

// p, decay: as in test-speculative-depth. The times are those of the RTX 5090, wide steps are interpolated
static sim_result simulate(const tokens & context, const tokens & answer, double p0, double decay, bool use_copies) {
    const auto step_ms = [](int32_t n_rows) { return n_rows <= 8 ? 4.75 + 0.77*n_rows : 10.8 + (n_rows - 8)*13.2/57; };

    std::mt19937 gen(1);
    double ms       = 0.0;
    int    n_tokens = 0;
    sim_result res;

    common_ngram_copy copy(4, 16);
    for (int run = 0; run < 20; ++run) {
        common_speculative_depth depth(2, 4);
        copy.begin();

        tokens all = context;
        all.insert(all.end(), answer.begin(), answer.end());
        size_t pos = context.size() - 1; // the last known token
        while (pos + 1 < all.size()) {
            const int32_t left = (int32_t) (all.size() - 1 - pos);

            tokens draft;
            if (use_copies) {
                copy.draft(tokens(all.begin(), all.begin() + pos), all[pos], left, draft);
            }
            const bool is_copy = !draft.empty();

            int32_t n_accepted = 0;
            int32_t n_draft    = (int32_t) draft.size();
            if (is_copy) {
                while (n_accepted < n_draft && draft[n_accepted] == all[pos + 1 + n_accepted]) {
                    ++n_accepted;
                }
                ms += step_ms(n_draft + 1);
            } else {
                n_draft = std::min(left, depth.n_draft());
                double p = p0;
                while (n_accepted < n_draft && gen()/4294967296.0 < p) {
                    ++n_accepted;
                    p *= decay;
                }
                depth.accept(n_accepted, n_draft);
                ms += step_ms(n_draft + 1) + 0.37*n_draft;
            }
            if (use_copies) {
                copy.accept(n_accepted, n_draft, is_copy);
            }
            res.n_copies += is_copy;

            const int32_t n_new = std::min(n_accepted + 1, left);
            pos      += n_new;
            n_tokens += n_new;
        }
    }
    res.speed = 1000.0*n_tokens/ms;
    return res;
}

static bool test_simulation() {
    const std::string edited = replace_all(replace_all(CODE, "n_line", "line_no"), "return false;", "return {};");

    // quotes: one own sentence, then a sentence of the text
    std::string quotes;
    std::vector<std::string> sentences;
    std::string prose = replace_all(PROSE, "\n", " ");
    for (size_t beg = 0, end; (end = prose.find(". ", beg)) != std::string::npos; beg = end + 2) {
        sentences.push_back(prose.substr(beg, end - beg) + ".");
    }
    const char * own[] = {
        "The story opens with a small problem that everybody knows.", "Someone from outside wants to help and is refused politely.",
        "Its last page returns to the beginning in a surprising way.", "What changes later is speed, not character.",
    };
    for (int i = 0; i < 4; ++i) {
        quotes += std::string(own[i]) + " \"" + sentences[3*i] + "\" ";
    }

    struct scenario {
        const char * name;
        tokens context;
        tokens answer;
        double p, decay;
        double min_gain;
        bool   copies;
    };
    const std::vector<scenario> scenarios = {
        { "edit",   tokenize(CODE),                    tokenize(edited), 0.942, 0.967, 1.10,  true  },
        { "quotes", tokenize(PROSE),                   tokenize(quotes), 0.659, 0.922, 1.20,  true  },
        { "prose",  tokenize("Write a short story."),  tokenize(PROSE),  0.659, 0.922, 0.99,  false },
        { "code",   tokenize("Write the functions."),  tokenize(CODE),   0.942, 0.967, 0.99,  false },
    };
    bool ok = true;
    printf("%-8s %14s %14s %8s %8s\n", "", "guesser only", "with copies", "gain", "copies");
    for (const auto & sc : scenarios) {
        const auto a = simulate(sc.context, sc.answer, sc.p, sc.decay, false);
        const auto b = simulate(sc.context, sc.answer, sc.p, sc.decay, true);
        const bool good = b.speed >= sc.min_gain*a.speed && (b.n_copies > 0 || !sc.copies);
        printf("%-8s %14.1f %14.1f %+7.1f%% %8d%s\n", sc.name, a.speed, b.speed, 100.0*(b.speed/a.speed - 1.0), b.n_copies, good ? "" : "  FAIL");
        ok = ok && good;
    }
    return ok;
}

int main() {
    setenv("ICEPICK_ON", "ngram-check,mtp-state", 1); // both are off by default
    test_table();
    test_search();
    test_rule();
    if (!test_simulation()) {
        return 1;
    }
    printf("OK\n");
    return 0;
}
