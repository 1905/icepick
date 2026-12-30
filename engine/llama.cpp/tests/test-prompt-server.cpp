// The server reads prompts on a device with lazy queues (see lazy-device.h), with and without the gains for the pauses between
// two prompt blocks: every answer has the same bits, and the host waits for fewer graphs while it reads.
//   test-prompt-server [name [part]]: only the runs with this text in their name, only one part of the requests (for slow builds):
//   read, chats, turns, copies, cancel

#include "ckpt-card.h"
#include "lazy-device.h"
#include "tiny-qwen4exp.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

int llama_server(int argc, char ** argv);

static constexpr int N_CTX    = 4096;
static constexpr int N_BATCH  = 512;
static constexpr int N_UBATCH = 256;

// n_linear: layers with a running memory, each one makes a checkpoint 137 KiB larger
static bool write_model(const std::string & file, int n_linear) {
    gguf_context_ptr meta = model_meta();
    gguf_context * g = meta.get();
    gguf_set_val_u32(g, "qwen4exp.context_length", N_CTX);
    if (n_linear > 1) {
        std::vector<int32_t> recurrent(n_linear, 1);
        std::vector<int32_t> ratios(n_linear, 0);
        recurrent.insert(recurrent.end(), { 0, 0 });
        ratios   .insert(ratios.end(),    { 4, 4 });
        gguf_set_val_u32 (g, "qwen4exp.block_count", n_linear + 2);
        gguf_set_arr_data(g, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_INT32, recurrent.data(), recurrent.size());
        gguf_set_arr_data(g, "qwen4exp.attention.compress_ratios",  GGUF_TYPE_INT32, ratios.data(),    ratios.size());
    }

    std::vector<std::string> tokens = { "<unk>", "<|im_start|>", "<|im_end|>", "<0x0A>", "\xe2\x96\x81" };
    std::vector<int32_t>     types  = { 2, 3, 3, 6, 1 };
    for (char c = '!'; (int) tokens.size() < N_VOC; c = c < '~' ? c + 1 : '~') {
        tokens.push_back(c < '~' ? std::string(1, c) : "t" + std::to_string(tokens.size()));
        types.push_back(1);
    }
    std::vector<const char *> ptrs;
    std::vector<float>        scores;
    for (const auto & t : tokens) {
        ptrs.push_back(t.c_str());
        scores.push_back(-(float) scores.size());
    }
    gguf_set_val_str (g, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str (g, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32 (g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32 (g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);

    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices  = cpu;
    mp.load_mtp = true;
    llama_model_ptr model(llama_model_init_from_user(g, set_tensor_data, nullptr, mp));
    if (!model) {
        return false;
    }
    llama_model_save_to_file(model.get(), file.c_str());

    // the lists with a value for each layer are saved without the MTP layer
    ggml_context * ctx = nullptr;
    gguf_context_ptr saved(gguf_init_from_file(file.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx }));
    ggml_context_ptr ctx_saved(ctx);
    if (!saved) {
        return false;
    }
    gguf_context_ptr whole(gguf_init_empty());
    gguf_set_kv(whole.get(), saved.get());
    gguf_set_kv(whole.get(), g);
    for (int64_t i = 0; i < gguf_get_n_tensors(saved.get()); ++i) {
        gguf_add_tensor(whole.get(), ggml_get_tensor(ctx, gguf_get_tensor_name(saved.get(), i)));
    }
    return gguf_write_to_file(whole.get(), file.c_str(), false);
}

static std::vector<int> text(int n, int seed) {
    std::vector<int> res(n);
    for (int i = 0; i < n; ++i) {
        res[i] = 5 + (i*7 + i/11*seed + seed*13) % (N_VOC - 5);
    }
    return res;
}

static std::vector<int> join(std::vector<int> a, const std::vector<int> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct client {
    httplib::Client http;
    std::string     out;
    bool            ok = true;

    explicit client(int port) : http("127.0.0.1", port) {
        http.set_read_timeout(60);
    }

    json post(const char * path, const json & body, bool compare = true) {
        const auto res = http.Post(path, body.dump(), "application/json");
        if (!res || res->status != 200) {
            fprintf(stderr, "%s failed: %s\n", path, res ? res->body.c_str() : "no answer");
            ok = false;
            return {};
        }
        json r = json::parse(res->body);
        if (compare) {
            json same;
            for (const char * k : { "tokens", "content", "completion_probabilities", "choices" }) {
                if (r.contains(k)) {
                    same[k] = r[k];
                }
            }
            for (const char * k : { "cache_n", "prompt_n", "predicted_n", "draft_n", "draft_n_accepted" }) {
                if (r.contains("timings") && r["timings"].contains(k)) {
                    same[k] = r["timings"][k];
                }
            }
            out += same.dump() + "\n";
        }
        return r;
    }

    std::vector<int> complete(const std::vector<int> & prompt, int n_predict, int n_probs = 0, bool compare = true) {
        const json r = post("/completion", {
            { "prompt", prompt }, { "n_predict", n_predict }, { "temperature", 0 }, { "return_tokens", true },
            { "ignore_eos", true }, { "n_probs", n_probs }, { "cache_prompt", true },
        }, compare);
        return ok ? r.at("tokens").get<std::vector<int>>() : std::vector<int>();
    }
};

struct result {
    std::string out;
    // of the log of the server
    int  n_copies  = 0; // long drafts, with a saved state
    int  n_kept    = 0; // all tokens of them were right
    int  n_refused = 0; // back to the saved state
    long n_saved   = 0; // bytes of the states on the host
    int n_waits     = 0; // times that the host waited for graphs while the prompts were read
    int n_downloads = 0; // copies from the device, while the chats were read and answered
    int n_states    = 0; // the same while chats took turns, without the copies that the host waited for
    int n_card  = 0; // states that stayed on the device (ckpt-card)
    int n_full  = 0; // states that found no room there
    int n_moved = 0; // pages that went to the host
    int n_pinned = 0; // allocations of pinned memory after the start
    int n_slow      = 0; // lines about a slow first word
    int n_slow_ok   = 0; // that name the launch that was made slow
    int n_slow_bad  = 0; // whose parts do not add up
};

static constexpr int SLOW_MS = 700;

static bool wait_ready(client & c) {
    for (int i = 0; i < 1200; ++i) {
        const auto res = c.http.Get("/health");
        if (res && res->status == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    fprintf(stderr, "the server did not start\n");
    return false;
}

// the server sleeps between the chats: the model and all states go, and come back
static void sleep_and_wake(client & c) {
    std::vector<int> chats[] = { text(1500, 21), text(900, 33) };
    for (int round = 0; round < 3; ++round) {
        for (const int i : { 0, 1, 0, 0, 1 }) {
            chats[i] = join(chats[i], c.complete(chats[i], 6, i));
            chats[i] = join(chats[i], text(9 + round, 60 + i));
        }
        bool sleeps = false;
        for (int i = 0; i < 400 && !sleeps && round < 2; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const auto res = c.http.Get("/props");
            sleeps = res && res->status == 200 && json::parse(res->body).value("is_sleeping", false);
        }
        c.ok = c.ok && (sleeps || round == 2);
    }
}

// two slots: chats that stay in their slot, a third one that takes turns with them, and requests at the same time
static void two_slots(client & c, int port) {
    std::vector<int> chats[] = { text(1500, 21), text(900, 33), text(700, 45) };
    const auto turn = [&](client & c, int i, int id_slot, bool compare) {
        const json r = c.post("/completion", {
            { "prompt", chats[i] }, { "n_predict", 8 }, { "temperature", 0 }, { "return_tokens", true }, { "ignore_eos", true }, { "id_slot", id_slot },
        }, compare);
        if (c.ok) {
            chats[i] = join(join(chats[i], r.at("tokens").get<std::vector<int>>()), text(11, 60 + i));
        }
    };
    int n = 0;
    for (const int i : { 0, 1, 0, 1, 2, 0, 1, 2, 1, 0, 2 }) {
        turn(c, i, i == 2 ? n++ % 2 : i, true);
    }
    // together their batches depend on the time, so only the work is tested
    for (int round = 0; round < 3; ++round) {
        client other(port);
        std::thread t([&]() { turn(other, 0, 0, false); });
        turn(c, 1 + round % 2, 1, false);
        t.join();
        c.ok = c.ok && other.ok;
    }
}

// A chat goes to a file while its checkpoints are on the device, and comes back later. The bytes of the file are compared too
static void chat_files(client & c, const std::string & dir, int port) {
    const auto slot = [&](const char * action, const char * name) {
        c.post((std::string("/slots/0?action=") + action).c_str(), { { "filename", name } }, false);
    };
    std::vector<int> chat = text(1500, 21);
    for (int turn = 0; turn < 3; ++turn) {
        chat = join(chat, c.complete(chat, 6));
        chat = join(chat, text(40 + turn, 5 + turn));
    }
    slot("save", "chat.bin");
    uint64_t hash = 14695981039346656037ull;
    size_t   size = 0;
    if (FILE * f = fopen((dir + "/chat.bin").c_str(), "rb")) {
        for (int b; (b = fgetc(f)) != EOF; ++size) {
            hash = (hash ^ (uint64_t) b)*1099511628211ull;
        }
        fclose(f);
    }
    c.ok   = c.ok && size > 0;
    c.out += "file of " + std::to_string(size) + " bytes, " + std::to_string(hash) + "\n";

    // a request that ends in the middle of its prompt, and the slot is saved at once: its checkpoints can still be in the queue
    for (const int ms : { 1, 10, 40, 120 }) {
        httplib::Client other("127.0.0.1", port);
        other.set_read_timeout(0, ms*1000);
        other.Post("/completion", json({ { "prompt", text(3000, 91 + ms) }, { "n_predict", 4 }, { "stream", true } }).dump(), "application/json");
        other.stop();
        slot("save", "stopped.bin");
    }
    c.complete(text(700, 33), 6);
    slot("restore", "chat.bin");
    chat = join(chat, text(30, 9));
    c.complete(chat, 6, 2);
    c.complete(join(std::vector<int>(chat.begin(), chat.begin() + 1530), text(20, 4)), 6, 2); // from a checkpoint of the file
}

// The first request is long, and its graphs take the memory that the pages left, before the first copy of text comes
static void full_device(client & c) {
    lazy::memory_real  = true;
    lazy::memory_other = lazy::memory_free - lazy::memory_used - (200ull << 20);
    c.complete(text(1500, 2), 300);
    c.complete(text(50, 2), 400);
}

// Checkpoints of more than 1 MiB, as those of the real model: only they use the stores of pinned memory (ckpt-store)
static void big_states(client & c) {
    std::vector<int> chat = text(300, 3);
    for (int turn = 0; turn < 8; ++turn) {
        chat = join(chat, c.complete(chat, 2));
        chat = join(chat, text(20 + turn, 50 + turn));
        std::this_thread::sleep_for(std::chrono::milliseconds(turn % 2 ? 300 : 0));
    }
}

static int child(const std::string & file, const std::string & model, int port, int seed, const std::string & cache_mib, const std::string & part) {
    ggml_backend_load_all();
    ggml_backend_register(&lazy::reg);
    lazy::random_order = seed > 0;
    lazy::rng.seed(seed);

    std::vector<std::string> args = {
        "llama-server", "-m", model, "--host", "127.0.0.1", "--port", std::to_string(port), "--device", "LAZY0", "-ngl", "99", "--fit", "off",
        "--parallel", part == "two" ? "2" : "1", "-fa", "on", "-t", "1", "-tb", "1", "-b", std::to_string(N_BATCH), "-ub", std::to_string(N_UBATCH), "-c", std::to_string(N_CTX),
        "--spec-type", "draft-mtp,ngram-mod", "--spec-draft-n-max", "4", "--spec-draft-n-base", "2", "--jinja", "--chat-template", "chatml", "--no-webui", "--cache-ram", cache_mib,
    };
    if (part == "sleep") {
        args.insert(args.end(), { "--sleep-idle-seconds", "1" });
    }
    const std::string dir = file + "-slots";
    if (part == "files") {
        mkdir(dir.c_str(), 0700);
        args.insert(args.end(), { "--slot-save-path", dir });
    }
    std::thread([args]() mutable {
        std::vector<char *> argv;
        for (auto & a : args) {
            argv.push_back(a.data());
        }
        _exit(100 + llama_server((int) argv.size(), argv.data()));
    }).detach();

    client c(port);
    c.http.set_read_timeout(600);
    if (!wait_ready(c)) {
        return 1;
    }
    result res;
    const int n_pinned = lazy::n_pinned;
    const auto with = [&](const char * name) { return part == "all" || part == name; };

    if (part == "sleep") {
        sleep_and_wake(c);
    }
    if (part == "two") {
        two_slots(c, port);
    }
    if (part == "big") {
        big_states(c);
    }
    if (part == "full") {
        full_device(c);
    }
    if (part == "files") {
        chat_files(c, dir, port);
        for (const char * name : { "/chat.bin", "/stopped.bin" }) {
            remove((dir + name).c_str());
        }
        rmdir(dir.c_str());
    }

    // reading only. The sizes: one token to one block and a rest, borders of blocks and batches, many blocks
    { LAZY_LOCK; lazy::count = {}; }
    if (with("read")) for (int n : { 1, 2, 4, 5, 8, 9, 35, 93, 128, 129, 185, N_UBATCH - 1, N_UBATCH, N_UBATCH + 4, N_UBATCH + 5, N_BATCH, N_BATCH + 4,
                   N_BATCH + N_UBATCH, N_BATCH + N_UBATCH + 4, 1121, 2509 }) {
        c.complete(text(n, n), 1, n % 2 ? 3 : 0);
    }
    { LAZY_LOCK; res.n_waits = lazy::count.n_waits; }

    // a launch that takes long once, as the first use of GPU code does: the log says it
    if (with("read")) {
        lazy::slow_graph_ms = SLOW_MS;
        c.complete(text(57, 8), 1);
    }

    if (with("chats")) {
    // the next turns of a chat, another text with the same start, and the same text again
    const std::vector<int> start = text(700, 3);
    std::vector<int> chat = start;
    for (int turn = 0; turn < 4; ++turn) {
        chat = join(chat, c.complete(chat, 12, turn % 2 ? 2 : 0));
        chat = join(chat, text(turn == 2 ? 600 : 7 + 20*turn, 50 + turn));
    }
    c.complete(join(start, text(300, 77)), 9);
    c.complete(join(start, text(300, 77)), 9);
    c.complete(join(start, text( 40, 78)), 9);

    // chats with a system prompt: a checkpoint in front of the user message, restored by the next chat
    for (const char * question : { "one two", "three four five six seven", "eight" }) {
        json messages = { { { "role", "system" }, { "content", "answer in short words" } }, { { "role", "user" }, { "content", question } } };
        for (int turn = 0; turn < 2; ++turn) {
            const json r = c.post("/v1/chat/completions", { { "messages", messages }, { "max_tokens", 6 }, { "temperature", 0 } });
            if (!c.ok) {
                return 1;
            }
            messages.push_back({ { "role", "assistant" }, { "content", r["choices"][0]["message"]["content"] } });
            messages.push_back({ { "role", "user" }, { "content", "and then" } });
        }
    }

    // a prompt that ends right in front of the end of the context, then the next request
    c.complete(text(N_CTX - 3, 5), 8);
    c.complete(text(N_CTX - 300, 5), 8);
    }

    { LAZY_LOCK; res.n_downloads = lazy::count.n_downloads; }

    // chats that take turns: the state of the old one goes to the prompt cache and comes back later. With and without a pause, in
    // which the server prepares memory for the next state
    std::vector<int> chats[] = { text(1500, 21), text(900, 33), text(40, 45) };
    int i_turn = 0;
    if (with("turns")) for (const int i : { 0, 1, 0, 1, 2, 0, 2, 1, 0 }) {
        if (++i_turn % 3 != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1250));
        }
        chats[i] = join(chats[i], c.complete(chats[i], 6, i_turn % 2 ? 2 : 0));
        chats[i] = join(chats[i], text(9 + i_turn, 60 + i_turn));
    }
    { LAZY_LOCK; res.n_states = lazy::count.n_downloads - res.n_downloads; }

    // copies of known text: long answers that repeat themselves, and prompts that begin with an answer of the model but go on in
    // another way than the model does, so that the copy of it is refused
    if (with("copies")) {
    c.complete(text(50, 2), 400);
    for (int i = 0; i < 4; ++i) {
        const std::vector<int> question = text(40 + i, 21 + i);
        const std::vector<int> answer   = c.complete(question, 40);
        c.complete(join(join(answer, text(90, 60 + i)), question), 60);
    }
    }

    // a request that ends in the middle of its prompt, at any point, then one that uses what is left of it
    const std::vector<int> stopped = text(3500, 91);
    if (with("cancel")) for (int ms : { 1, 5, 20, 60, 150 }) {
        httplib::Client other("127.0.0.1", port);
        other.set_read_timeout(0, ms*1000);
        other.Post("/completion", json({ { "prompt", stopped }, { "n_predict", 4 }, { "stream", true } }).dump(), "application/json");
        other.stop();
        // how much of it is there depends on the time, so the blocks and the last digits can differ, but not the words
        const auto tokens = c.complete(join(std::vector<int>(stopped.begin(), stopped.begin() + 2900), text(30, ms)), 3, 0, false);
        c.out += json(tokens).dump() + "\n";

        // and a chat that comes back while its state can still be on its way: the request that took its place ends at once
        for (const bool again : { false, true }) {
            const auto next = c.complete(chats[0], 3, 0, false);
            c.out += json(next).dump() + "\n";
            if (!again) {
                if (ms > 5) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1250));
                }
                httplib::Client third("127.0.0.1", port);
                third.set_read_timeout(0, ms*1000);
                third.Post("/completion", json({ { "prompt", text(2000, ms) }, { "n_predict", 4 }, { "stream", true } }).dump(), "application/json");
                third.stop();
            }
        }
    }
    if (!c.ok) {
        return 1;
    }

    const auto card = common_card_memory::get_stats();
    FILE * f = fopen(file.c_str(), "wb");
    const bool ok = f && fprintf(f, "%d %d %d %d %d %d %d\n%s", res.n_waits, res.n_downloads, res.n_states, (int) card.n_saved, (int) card.n_full,
        (int) card.n_moved, lazy::n_pinned - n_pinned, c.out.c_str()) > 0;
    return f && fclose(f) == 0 && ok ? 0 : 1;
}

static bool load(const std::string & file, result & res) {
    FILE * f = fopen(file.c_str(), "rb");
    if (!f) {
        return false;
    }
    const bool ok = fscanf(f, "%d %d %d %d %d %d %d\n", &res.n_waits, &res.n_downloads, &res.n_states, &res.n_card, &res.n_full, &res.n_moved, &res.n_pinned) == 7;
    char buf[4096];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0; ) {
        res.out.append(buf, n);
    }
    fclose(f);
    remove(file.c_str());
    return ok && !res.out.empty();
}

static void read_log(const std::string & file, result & res) {
    FILE * f = fopen(file.c_str(), "rb");
    if (!f) {
        return;
    }
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        int a = 0;
        int b = 0;
        long bytes = 0;
        if (const char * p = strstr(line, "spec target save: "); p && sscanf(p, "spec target save: draft = %d, bytes = %ld", &a, &bytes) == 2) {
            res.n_copies++;
            res.n_saved += bytes;
        } else if (const char * p = strstr(line, "accepted "); p && sscanf(p, "accepted %d/%d draft", &a, &b) == 2) {
            res.n_refused += strstr(p, "(restore checkpoint)") != nullptr;
            res.n_kept    += a == b && b >= 48;
        } else if (const char * p = strstr(line, "slow first word: ")) {
            double total, late, words, queue, save, load, page, pin, free, build, start, longest, device, other;
            const bool ok = sscanf(p, "slow first word: %lf ms, %lf more than to read %d tokens: template and words %lf, queue %lf, save %lf, load back %lf, "
                "wait for a page %lf, pin %lf, free %lf, build graphs %lf, start graphs %lf (longest %lf), wait for the device %lf, other %lf",
                &total, &late, &a, &words, &queue, &save, &load, &page, &pin, &free, &build, &start, &longest, &device, &other) == 15;
            const double sum = words + queue + save + load + page + pin + free + build + start + device + other;
            res.n_slow++;
            res.n_slow_ok  += ok && a >= 30 && a <= 57 && longest >= SLOW_MS && start >= longest && late >= SLOW_MS - 150;
            res.n_slow_bad += !ok || sum < 0.98*total - 8 || sum > 1.05*total + 8;
        }
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    if (argc == 8 && strcmp(argv[1], "child") == 0) {
        const int rc = child(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), argv[6], argv[7]);
        fflush(nullptr);
        _exit(rc); // the server still runs
    }

    const std::string only = argc > 1 ? argv[1] : "";
    const std::string part = argc > 2 ? argv[2] : "all";

    const std::string base = "test-prompt-server-" + std::to_string(getpid());
    if (!write_model(base + ".gguf", 1) || !write_model(base + "-big.gguf", 12)) {
        fprintf(stderr, "failed to write the model\n");
        return 1;
    }

    // the switches are read once per process
    const std::string write = "ckpt-gpu,ckpt-first,plan-ahead,follow-ahead,one-upload,quiet-yield";
    const std::string follow = "word-memory,special-scan,one-render,feed-tail,first-word-first,inject-ahead,draft-card,ahead-once,card-spare"; // for the wait before the first word
    const std::string gains = "ckpt-ahead,ckpt-load,ckpt-same,prompt-small,mtp-fetch,state-ahead,nextn-host,outputs-ahead," + write + "," + follow;
    // states stay on the device: pages so small that every tensor crosses their borders. With room for all of them, and with so little
    // room that they go to the host all the time or do not fit at all. It is on by default, the name is for older builds
    const char * card      = "ICEPICK_ON=follow-ahead,ckpt-card ICEPICK_CARD_PAGE_KIB=4 ICEPICK_CARD_KIB=262144";
    const char * card_tiny = "ICEPICK_ON=follow-ahead,ckpt-card ICEPICK_CARD_PAGE_KIB=3 ICEPICK_CARD_KIB=1500";
    const char * card_less = "ICEPICK_ON=follow-ahead,ckpt-card ICEPICK_CARD_PAGE_KIB=3 ICEPICK_CARD_KIB=99"; // not one state fits
    const char * card_big  = "ICEPICK_ON=follow-ahead,ckpt-card ICEPICK_CARD_PAGE_KIB=64 ICEPICK_CARD_KIB=2880"; // one checkpoint fits
    const char * card_full = "ICEPICK_ON=follow-ahead,ckpt-card ICEPICK_CARD_KIB=262144"; // one piece with pages of the real size, it never goes back
    struct run {
        const char * name; std::string off; int seed; const char * cache_mib = "8192"; const char * env = "ICEPICK_ON=follow-ahead"; const char * part = nullptr;
        bool with_card() const { return strstr(env, "ICEPICK_CARD_KIB") != nullptr; }
    } runs[] = {
        { "without",          gains,                                           0 },
        { "all, late",        "",                                              0 },
        { "all, random 1",    "",                                              1 },
        { "all, random 2",    "",                                              2 },
        { "no ckpt-ahead",    "ckpt-ahead",                                    0 },
        { "no ckpt-load",     "ckpt-load",                                     0 },
        { "no ckpt-same",     "ckpt-same",                                     0 },
        { "no prompt-small",  "prompt-small",                                  0 },
        { "no mtp-fetch",     "mtp-fetch",                                     0 },
        { "no prompt-ahead",  "prompt-ahead",                                  0 },
        { "no state-ahead",   "state-ahead",                                   0 },
        // so little memory for the old chats that some of them go again
        { "small, without",   gains,                                           0, "3" },
        { "small, late",      "",                                              0, "3" },
        { "small, random",    "",                                              3, "3" },
        { "none for writing", write,                                           0 },
        { "no nextn-host",    "nextn-host",                                    0 },
        { "no outputs-ahead", "outputs-ahead",                                 0 },
        { "no first-word-first", "first-word-first",                           0 },
        { "none for the first word", follow,                                   1 },
        { "card, late",       "",                                              0, "8192", card },
        { "card, random 1",   "",                                              1, "8192", card },
        { "card, random 2",   "",                                              2, "8192", card },
        { "tiny card, late",  "",                                              0, "8192", card_tiny },
        { "tiny card, rand 1", "",                                             1, "8192", card_tiny },
        { "tiny card, rand 2", "",                                             2, "8192", card_tiny },
        { "small, card",      "",                                              3, "3",    card },
        { "small, tiny card", "",                                              4, "3",    card_tiny },
        { "card without room", "",                                             0, "8192", card_less },
        // the server sleeps and loads the model again
        { "sleep, without",   "",                                              0, "8192", "ICEPICK_ON=follow-ahead", "sleep" },
        { "sleep, card",      "",                                              0, "8192", card,      "sleep" },
        { "sleep, tiny card", "",                                              1, "8192", card_tiny, "sleep" },
        { "two slots, without", "",                                            0, "8192", "ICEPICK_ON=follow-ahead", "two" },
        { "two slots, card",  "",                                              0, "8192", card,      "two" },
        { "two slots, tiny card", "",                                          1, "8192", card_tiny, "two" },
        { "big states, without", "",                                           0, "8192", "ICEPICK_ON=follow-ahead", "big" },
        { "big states, tiny card", "",                                         0, "8192", card_big, "big" },
        { "files, without",   "",                                              0, "8192", "ICEPICK_ON=follow-ahead", "files" },
        { "files, card",      "",                                              0, "8192", card,      "files" },
        { "files, tiny card", "",                                              1, "8192", card_tiny, "files" },
        // no memory is left on the device when the first copy comes: its state has a place only if it got one at the start
        { "full, no ckpt-first", "ckpt-first",                                 0, "8192", card_full, "full" },
        { "full",             "",                                              0, "8192", card_full, "full" },
    };
    const int n_runs = sizeof(runs)/sizeof(runs[0]);
    const int port   = 10240 + getpid() % 160 * 64; // tests beside each other have other ports, and none is one of an outgoing connection

    // the first run with the same requests and the same size of the cache
    const auto ref_of = [&](int i) {
        int i_ref = 0;
        while (strcmp(runs[i_ref].cache_mib, runs[i].cache_mib) != 0 || (runs[i_ref].part != nullptr) != (runs[i].part != nullptr) ||
                (runs[i].part != nullptr && strcmp(runs[i_ref].part, runs[i].part) != 0)) {
            i_ref++;
        }
        return i_ref;
    };
    std::vector<bool> used(n_runs);
    for (int i = 0; i < n_runs; ++i) {
        if (std::string(runs[i].name).find(only) != std::string::npos) {
            used[i] = used[ref_of(i)] = true;
        }
    }

    std::string all;
    for (int i = 0; i < n_runs; ++i) {
        if (!used[i]) {
            continue;
        }
        const std::string file = base + "-" + std::to_string(i);
        const std::string off  = runs[i].off + (runs[i].with_card() ? "" : ",ckpt-card");
        all += "LLAMA_TRACE=2 " + std::string(runs[i].env) + " ICEPICK_OFF=" + off + " '" + argv[0] + "' child " + file + " " + base + (runs[i].part && (strcmp(runs[i].part, "big") == 0 || strcmp(runs[i].part, "full") == 0) ? "-big.gguf " : ".gguf ") + std::to_string(port + i) + " " +
            std::to_string(runs[i].seed) + " " + runs[i].cache_mib + " " + (runs[i].part ? runs[i].part : part) + " > " + file + ".log 2>&1 & ";
    }
    if (system((all + "wait").c_str()) != 0) {
        fprintf(stderr, "failed to start the runs\n");
        return 1;
    }

    int n_fail = 0;
    std::vector<result> res(n_runs);
    for (int i = 0; i < n_runs; ++i) {
        if (!used[i]) {
            continue;
        }
        const std::string file = base + "-" + std::to_string(i);
        if (!load(file, res[i])) {
            printf("%-18s FAILED to run, see %s.log\n", runs[i].name, file.c_str());
            n_fail++;
            continue;
        }
        read_log(file + ".log", res[i]);
        const int n_fail_before = n_fail;
        const bool same = res[i].out == res[ref_of(i)].out;
        printf("%-18s the host waited %3d times while it read, %4d downloads in the chats, %4d while they take turns, %2d copies (%2d kept, %d refused), "
                "%5ld KiB saved on the host, %zu bytes of answers: %s\n", runs[i].name, res[i].n_waits, res[i].n_downloads, res[i].n_states,
                res[i].n_copies, res[i].n_kept, res[i].n_refused, res[i].n_saved/1024, res[i].out.size(), same ? "same" : "DIFFERENT");
        printf("%-18s %d times pinned memory after the start, %d lines about a slow first word, %d name the slow launch, %d do not add up\n", "",
                res[i].n_pinned, res[i].n_slow, res[i].n_slow_ok, res[i].n_slow_bad);
        if (runs[i].with_card()) {
            const bool is_tiny = runs[i].env == card_tiny;
            const bool is_less = runs[i].env == card_less;
            printf("%-18s %d states stayed on the device, %d found no room, %d pages went to the host\n", "", res[i].n_card, res[i].n_full, res[i].n_moved);
            if (is_less ? res[i].n_card > 0 || res[i].n_full == 0 : res[i].n_card == 0) {
                printf("FAILED: the run does not test it\n");
                n_fail++;
            }
            if ((runs[i].env == card_big && res[i].n_full == 0) || (is_tiny && part == "all" && (res[i].n_moved == 0 || res[i].n_full == 0))) {
                printf("FAILED: the run does not test it\n");
                n_fail++;
            }
            // with room for every state nothing is pinned, except when the model is loaded again after a sleep
            if (runs[i].env == card && res[i].n_pinned > 0 && !(runs[i].part && strcmp(runs[i].part, "sleep") == 0)) {
                printf("FAILED: memory is pinned although the states have room on the device\n");
                n_fail++;
            }
            // a chat that is too large for the pages gets memory that is pinned in the pauses, as without them
            if (is_less && part == "all" && res[i].n_pinned == 0) {
                printf("FAILED: no memory was prepared for the state of a large chat\n");
                n_fail++;
            }
        }
        if (runs[i].env == card_full) {
            const bool on_host = res[i].n_saved/1024 > 1000L*res[i].n_copies; // 1.6 MiB each
            if (res[i].n_copies == 0 || on_host != (runs[i].off == "ckpt-first")) {
                printf("FAILED: %s\n", res[i].n_copies == 0 ? "there is no copy" : on_host ? "the state before a copy goes to the host" : "the run does not test it");
                n_fail++;
            }
        }
        if (runs[i].part == nullptr && (part == "all" || part == "read") && (res[i].n_slow_ok == 0 || res[i].n_slow_bad > 0)) {
            printf("FAILED: no line, or a wrong one, about the launch that took %d ms\n", SLOW_MS);
            n_fail++;
        }
        n_fail += !same;
        if (n_fail == n_fail_before) { // else it says why
            remove((file + ".log").c_str());
        }
    }
    remove((base + ".gguf").c_str());
    remove((base + "-big.gguf").c_str());
    if (!only.empty() || part != "all") { // the runs below are compared with each other
        printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
        return n_fail == 0 ? 0 : 1;
    }
    if (n_fail == 0 && (res[1].n_waits >= res[4].n_waits || res[1].n_waits >= res[7].n_waits || res[1].n_waits >= res[8].n_waits ||
                res[1].n_downloads >= res[6].n_downloads || res[1].n_states <= res[10].n_states || res[12].n_states <= res[11].n_states)) {
        printf("FAILED: the gains do not save waits or copies, or the host waits for the states of the old chats\n");
        n_fail++;
    }
    if (n_fail == 0 && (res[0].n_kept == 0 || res[0].n_refused == 0 || res[1].n_copies != res[0].n_copies || res[1].n_refused != res[0].n_refused)) {
        printf("FAILED: no long copy was kept, or none was refused\n");
        n_fail++;
    }
    if (n_fail == 0 && res[1].n_saved >= res[0].n_saved/10) {
        printf("FAILED: the state before a copy comes to the host\n");
        n_fail++;
    }
    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
