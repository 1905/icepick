// ckpt-card: a state that stays on the device has the same bytes as one that goes to the host at once, wherever its pages are, and
// no page is read or used again before the copy to it is done. On a device with lazy queues, so a missing wait shows every time.

#include "ckpt-card.h"
#include "common.h"
#include "lazy-device.h"
#include "tiny-qwen4exp.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { printf("FAILED: %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

static void pause_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

struct chat {
    llama_context * ctx;
    llama_pos       pos = 0;

    bool decode(int n, int seed) {
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i, ++pos) {
            batch.add((pos*7 + seed) % 113 + pos % 11, pos, 0, i == n - 1);
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0; // only queued
    }
    std::vector<uint8_t> state(llama_state_seq_flags flags) const { // the reference
        llama_synchronize(ctx);
        std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx, 0, flags));
        const size_t n = llama_state_seq_get_data_ext(ctx, res.data(), res.size(), 0, flags);
        res.resize(n);
        return res;
    }
};

struct saved {
    std::vector<uint8_t> host;
    common_card_image    image;

    bool save(const chat & c, llama_state_seq_flags flags) {
        image.reset(); // the thread can still write to the old memory
        host.assign(llama_state_seq_get_size_ext(c.ctx, 0, flags), 0xEE);
        return image.save(c.ctx, host.data(), host.size(), 0, flags);
    }
};

static constexpr size_t PAGE = 5*1024;
static size_t n_pages = 0;

// room for this many bytes. The thread keeps at most half of the pages free, so a state has to be larger than that to be moved
static bool start_card(size_t size) {
    setenv("ICEPICK_CARD_KIB", std::to_string(std::max(size/1024 + 1, 33*PAGE/1024)).c_str(), 1);
    const bool res = common_card_memory::start(&lazy::device);
    n_pages = common_card_memory::get_stats().n_pages;
    return res;
}
static void move_all(bool on) { common_card_memory::set_state_size(on ? n_pages*PAGE : 0); }

int main() {
    unsetenv("ICEPICK_OFF"); // it is on by default
    setenv("ICEPICK_CARD_PAGE_KIB", std::to_string(PAGE/1024).c_str(), 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ggml_backend_load_all();
    ggml_backend_register(&lazy::reg);
    gguf_context_ptr meta = model_meta();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[] = { &lazy::device, nullptr };
    mp.devices      = devs;
    mp.n_gpu_layers = 99;
    mp.load_mtp     = true;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mp));
    CHECK(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1536; cp.n_batch = 512; cp.n_ubatch = 256; cp.n_seq_max = 1; cp.n_rs_seq = 4; cp.n_threads = 1; cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx);
    chat c { ctx.get() };
    CHECK(c.decode(300, 1) && c.decode(77, 1));
    llama_synchronize(c.ctx);

    CHECK(!common_card_memory::active() && !common_card_memory::can_hold(1, 0) && !common_card_memory::always_holds(1, 0));
    using card = common_card_memory;
    printf("a checkpoint has %zu bytes, the chat %zu\n", c.state(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY).size(), c.state(0).size());

    for (const llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, LLAMA_STATE_SEQ_FLAGS_NONE }) {
        const auto ref = c.state(flags);
        CHECK(start_card(ref.size()*8/5));
        saved a;
        CHECK(a.save(c, flags) && a.image.on_card());
        CHECK(c.decode(5, 9)); // the graph is behind the copy and changes the state

        // the thread wants every page now, but the copies are still in the queue
        move_all(true);
        pause_ms(50);
        CHECK(a.image.on_card() && card::get_stats().n_moved == 0);
        llama_synchronize(c.ctx);
        move_all(false);
        card::complete_all();

        // the bytes that come to the host, all pages, one after the other
        a.image.to_host();
        CHECK(!a.image.on_card() && a.host == ref);
        const auto later = c.state(flags);
        CHECK(later != ref);

        // back to the context: from the host, then from the device, then with only some of the pages on the device
        CHECK(llama_state_seq_set_data_ext(c.ctx, a.host.data(), a.host.size(), 0, flags) == ref.size());
        CHECK(c.state(flags) == ref);
        for (int part = 0; part < 2; ++part) {
            saved b;
            CHECK(b.save(c, flags));
            const size_t before = card::get_stats().n_moved; // the thread can begin with complete_all()
            llama_synchronize(c.ctx);
            card::complete_all();
            if (part == 1) { // until the first pages are gone
                move_all(true);
                while (card::get_stats().n_moved < before + 2) {
                    std::this_thread::yield();
                }
                move_all(false);
                CHECK(b.image.on_card());
            }
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, -1, -1);
            c.pos = 0;
            CHECK(c.decode(200, 5));
            if (flags == LLAMA_STATE_SEQ_FLAGS_NONE) {
                CHECK(b.image.load(c.ctx, 0, flags, false) == ref.size());
                b.image.reset(); // the copies from the device are still queued, those from the host must be done
                std::fill(b.host.begin(), b.host.end(), 0x11);
                CHECK(c.state(flags) == ref);
            }
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, -1, -1);
            c.pos = 377;
            CHECK(llama_state_seq_set_data_ext(c.ctx, a.host.data(), a.host.size(), 0, flags) == ref.size() || flags != LLAMA_STATE_SEQ_FLAGS_NONE);
            if (flags != LLAMA_STATE_SEQ_FLAGS_NONE) { // a checkpoint needs the rest of its chat: start again
                c.pos = 0;
                llama_memory_seq_rm(llama_get_memory(c.ctx), 0, -1, -1);
                CHECK(c.decode(300, 1) && c.decode(77, 1));
                llama_synchronize(c.ctx);
                CHECK(c.decode(5, 9));
                llama_synchronize(c.ctx);
                CHECK(b.image.load(c.ctx, 0, flags, false) == ref.size());
                CHECK(c.state(flags) == ref);
            }
        }
        a.image.reset();
        card::stop();
    }

    // pages of a state that goes before its copies are done are not free
    CHECK(start_card(c.state(LLAMA_STATE_SEQ_FLAGS_NONE).size()*7/2));
    {
        saved a;
        CHECK(a.save(c, LLAMA_STATE_SEQ_FLAGS_NONE));
        const size_t n_free = card::get_stats().n_free;
        a.image.reset();
        CHECK(card::get_stats().n_free == n_free);
        llama_synchronize(c.ctx);
        card::complete_all();
        CHECK(card::get_stats().n_free == n_pages);
    }

    // no room: the state is refused as a whole, and the room comes back
    {
        std::vector<saved> many(2000);
        size_t n = 0;
        while (n < many.size() && many[n].save(c, LLAMA_STATE_SEQ_FLAGS_NONE)) {
            n++;
        }
        CHECK(n > 0 && n < many.size() && !many[n].image.on_card());
        CHECK(!card::can_hold(many[0].host.size(), 0));
        llama_synchronize(c.ctx);
        card::complete_all();
        const auto ref = c.state(LLAMA_STATE_SEQ_FLAGS_NONE);
        for (size_t i = 0; i < n; i += 3) {
            many[i].image.to_host();
            CHECK(many[i].host == ref);
        }
        CHECK(card::can_hold(many[0].host.size(), 0));
    }
    CHECK(card::get_stats().n_free == n_pages);

    // no page is free, but the states are complete: a new checkpoint waits until the thread has moved enough of the old ones
    {
        const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_NONE;
        const auto ref = c.state(flags);
        std::vector<saved> many(2000);
        size_t n = 0;
        while (n < many.size() && many[n].save(c, flags)) {
            n++;
        }
        CHECK(n > 1 && !card::can_hold(ref.size(), 0));
        CHECK(!card::make_room(ref.size(), 0)); // all copies are still in the queue
        llama_synchronize(c.ctx);
        card::set_busy(true); // no room is made ahead
        card::complete_all();
        CHECK(card::make_room(ref.size(), 0));
        saved a;
        CHECK(a.save(c, flags));
        CHECK(!card::make_room(1000*ref.size(), 0));
        llama_synchronize(c.ctx);
        card::complete_all();
        a.image.to_host();
        CHECK(a.host == ref);
        for (size_t i = 0; i < n; ++i) { // the moved ones and the others
            many[i].image.to_host();
            CHECK(many[i].host == ref);
        }
        card::set_busy(false);
    }
    CHECK(card::get_stats().n_free == n_pages);

    // host memory of old checkpoints is used again, and never by two at a time
    {
        const card::untouched scope(true);
        std::vector<common_ckpt_data> blocks(6);
        for (int round = 0; round < 3; ++round) {
            for (size_t i = 0; i < blocks.size(); ++i) {
                common_ckpt_data().swap(blocks[i]);
                blocks[i].resize((5 << 20) + i*1000);
                std::fill(blocks[i].begin(), blocks[i].end(), (uint8_t) (10*round + i));
            }
            for (size_t i = 0; i < blocks.size(); ++i) {
                CHECK(blocks[i].front() == 10*round + i && blocks[i].back() == 10*round + i);
            }
        }
        std::vector<const uint8_t *> before;
        for (auto & b : blocks) {
            before.push_back(b.data());
        }
        blocks.clear();
        common_ckpt_data again(5 << 20);
        CHECK(std::find(before.begin(), before.end(), again.data()) != before.end());
    }

    // rows of the draft state
    {
        std::vector<uint8_t *> rows;
        while (uint8_t * p = card::row_alloc(4096)) {
            rows.push_back(p);
        }
        CHECK(rows.size() == 64 && card::row_alloc(1 << 20) == nullptr);
        for (uint8_t * p : rows) {
            card::row_free(p);
        }
    }

    // another program takes memory: the device gets pieces back while the server is idle, and no state is lost
    card::stop();
    {
        const size_t size = c.state(LLAMA_STATE_SEQ_FLAGS_NONE).size();
        setenv("ICEPICK_CARD_PAGE_KIB", "16", 1);
        CHECK(start_card(std::max<size_t>(3*size, 5*32*16*1024)));
        const size_t n_all = n_pages;
        CHECK(n_all >= 5*32);
        lazy::memory_real = true;
        const auto free_now = [&]() { return lazy::memory_free - lazy::memory_used - lazy::memory_other; };
        std::vector<saved> live(2);
        const auto ref = c.state(LLAMA_STATE_SEQ_FLAGS_NONE);
        CHECK(live[0].save(c, LLAMA_STATE_SEQ_FLAGS_NONE) && live[1].save(c, LLAMA_STATE_SEQ_FLAGS_NONE));

        card::set_busy(true);
        lazy::memory_other = free_now() - (384ull << 20) + 40*16*1024; // two pieces of 32 pages are missing
        pause_ms(30);
        CHECK(card::get_stats().n_pages == n_all); // not beside a request
        card::set_busy(false);
        pause_ms(30);
        CHECK(card::get_stats().n_pages == n_all); // the copies are still in the queue
        llama_synchronize(c.ctx);
        card::complete_all();
        card::wait_idle();
        printf("%zu of %zu pages are left, %zu MiB are free\n", card::get_stats().n_pages, n_all, free_now() >> 20);
        CHECK(card::get_stats().n_pages == n_all - 64 && card::get_stats().n_given == 64 && free_now() >= 384ull << 20);
        // the thread keeps half of the pages free, now of fewer pages. The two states do not share a page
        const size_t half = (n_all - 64)/2*16*1024;
        CHECK(card::always_holds(half, 0) && card::always_holds(half - 1, 0) && !card::always_holds(half + 1, 0));
        CHECK(card::always_holds(half - 16*1024, 1) && !card::always_holds(half - 1, 1) && !card::always_holds(n_all/2*16*1024, 0));
        for (auto & s : live) {
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, -1, -1);
            CHECK(s.image.on_card() ? s.image.load(c.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE, false) == ref.size() :
                llama_state_seq_set_data_ext(c.ctx, s.host.data(), s.host.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == ref.size());
            CHECK(c.state(LLAMA_STATE_SEQ_FLAGS_NONE) == ref);
        }

        // nothing is left for it: one piece stays, states that do not fit are refused
        lazy::memory_other = lazy::memory_free;
        card::set_busy(true);
        card::set_busy(false);
        llama_synchronize(c.ctx);
        card::complete_all();
        card::wait_idle();
        const size_t n_left = card::get_stats().n_pages;
        CHECK(n_left >= 32 && n_left < 64 && card::active() && card::get_stats().min_free == 0);
        for (auto & s : live) {
            s.image.to_host();
            CHECK(s.host == ref);
        }
        lazy::memory_real  = false;
        lazy::memory_other = 0;

        // the pool ends while a state is on the device (the server sleeps, or gets another model), and the next one has other pages
        const bool fits = live[0].save(c, LLAMA_STATE_SEQ_FLAGS_NONE);
        llama_synchronize(c.ctx);
        card::complete_all();
        card::stop();
        CHECK(!card::active() && !live[0].image.on_card() && !card::can_hold(1, 0));
        printf("a state on the device at the end of the pool: %d\n", fits);
        setenv("ICEPICK_CARD_PAGE_KIB", std::to_string(PAGE/1024).c_str(), 1);
        CHECK(start_card(3*size));
        saved b;
        CHECK(b.save(c, LLAMA_STATE_SEQ_FLAGS_NONE));
        live.clear(); // the old states go later than their pool
        llama_synchronize(c.ctx);
        card::complete_all();
        b.image.to_host();
        CHECK(b.host == ref);
    }
    CHECK(card::get_stats().n_free == n_pages);

    // the thread frees large host memory
    {
        const size_t n_before = card::get_stats().n_freed;
        {
            common_ckpt_data  a(40 << 20, 1);
            common_state_data b(90 << 20, 2);
            common_ckpt_data  small(1000, 3);
        }
        card::wait_idle();
        CHECK(card::get_stats().n_freed == n_before + 2);
    }

    // Checkpoints of two contexts, the target and a draft model with a large state of its own. Their queues know nothing of each other:
    // no page may be written in one of them while the other one still reads it
    {
        llama_context_ptr ctx_b(llama_init_from_model(model.get(), cp));
        CHECK(ctx_b);
        chat d { ctx_b.get() };
        CHECK(d.decode(290, 4) && d.decode(33, 4));
        const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_NONE;
        const auto ref_c = c.state(flags);
        const auto ref_d = d.state(flags);
        CHECK(ref_c != ref_d);
        card::stop();
        CHECK(start_card(3*(ref_c.size() + ref_d.size() + 2*PAGE)));

        lazy::random_order = true;
        std::mt19937 rng(5);
        size_t n_pairs = 0;
        size_t n_loads = 0;
        {
            std::vector<std::unique_ptr<common_prompt_checkpoint>> live(3);
            const auto complete = [&]() {
                llama_synchronize(c.ctx);
                llama_synchronize(d.ctx);
                for (auto & k : live) {
                    if (k) {
                        k->finish_queued();
                    }
                }
                card::complete_all();
            };
            for (int i = 0; i < 600; ++i) {
                auto & k = live[rng() % live.size()];
                switch (rng() % 5) {
                    case 0:
                        k.reset();
                        break;
                    case 1:
                    case 2:
                        k = std::make_unique<common_prompt_checkpoint>();
                        k->update_queued(c.ctx, d.ctx, 0, flags, 0);
                        n_pairs += k->card_tgt.on_card() && k->card_dft.on_card();
                        break;
                    case 3:
                        if (k) { // as the server does it: the checkpoints are complete, the way back to the target is only queued
                            complete();
                            CHECK(k->load_tgt(c.ctx, 0, flags, true) && k->load_dft(d.ctx, 0, flags, true));
                            n_loads++;
                            if (rng() % 2) {
                                k.reset();
                            }
                        }
                        break;
                    case 4:
                        complete();
                        break;
                }
                if (i % 50 == 49) {
                    CHECK(c.state(flags) == ref_c && d.state(flags) == ref_d);
                }
            }
            complete();
            for (auto & k : live) {
                if (k) {
                    k->card_tgt.to_host();
                    k->card_dft.to_host();
                    CHECK(std::equal(ref_c.begin(), ref_c.end(), k->data_tgt.begin(), k->data_tgt.end()));
                    CHECK(std::equal(ref_d.begin(), ref_d.end(), k->data_dft.begin(), k->data_dft.end()));
                }
            }
        }
        printf("%zu checkpoints of two contexts on the device, %zu went back\n", n_pairs, n_loads);
        CHECK(n_pairs > 100 && n_loads > 50);
        lazy::random_order = false;
        card::stop();
        CHECK(start_card(3*c.state(flags).size()));
    }

    // The state before a copy of text on a device that is nearly full: with memory from the start it always has a place, whatever the
    // tokens are that can still be taken back. Without, it is refused
    for (const bool first : { false, true }) {
        const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
        llama_context_ptr ctx_e(llama_init_from_model(model.get(), cp));
        CHECK(ctx_e);
        chat e { ctx_e.get() };
        lazy::memory_real = true;
        CHECK(!first || llama_state_seq_prepare_device(e.ctx, 0) > 0);
        for (const int n : { 300, 1, 2, 3, 4, 5, 6, 40 }) {
            CHECK(e.decode(n, 4));
            const auto ref = e.state(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            lazy::memory_other = 0;
            lazy::memory_other = lazy::memory_free - lazy::memory_used - (200ull << 20);
            const size_t used = lazy::memory_used;
            common_prompt_checkpoint k;
            CHECK(k.try_update_tgt(e.ctx, 0, flags) == first && lazy::memory_used == used);
            if (first) {
                const llama_pos pos = e.pos;
                CHECK(e.decode(5, 9) && k.load_tgt(e.ctx, 0, flags) && llama_memory_seq_rm(llama_get_memory(e.ctx), 0, pos, -1));
                e.pos = pos;
                CHECK(e.state(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ref);
            }
        }
        llama_synchronize(e.ctx);
        lazy::memory_real  = false;
        lazy::memory_other = 0;
    }

    // states come and go while the thread moves pages, in random order
    lazy::random_order = true;
    std::mt19937 rng(3);
    const auto ref = c.state(LLAMA_STATE_SEQ_FLAGS_NONE);
    std::vector<saved> live(6);
    move_all(true);
    for (int i = 0; i < 400; ++i) {
        saved & s = live[rng() % live.size()];
        switch (rng() % 4) {
            case 0: s.image.reset(); break;
            case 1: s.save(c, LLAMA_STATE_SEQ_FLAGS_NONE); break;
            case 2: llama_synchronize(c.ctx); card::complete_all(); break;
            case 3: if (s.image.on_card()) { CHECK(s.image.load(c.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE, false) == ref.size()); } break;
        }
        card::set_busy(rng() % 2);
    }
    CHECK(c.state(LLAMA_STATE_SEQ_FLAGS_NONE) == ref);
    card::complete_all();
    for (auto & s : live) {
        if (s.image.on_card()) {
            s.image.to_host();
            CHECK(s.host == ref);
        }
    }
    live.clear();
    card::set_busy(false);
    card::wait_idle();
    const auto st = card::get_stats();
    printf("%zu states saved, %zu pages moved\n", st.n_saved, st.n_moved);
    CHECK(st.n_free == n_pages && st.n_images == 0 && st.n_moved > 100);
    card::stop();
    CHECK(!card::active());
    printf("OK\n");
    fflush(nullptr);
    _Exit(0); // the queues of the device go in any order at the end
}
