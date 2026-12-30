// The memory of the context checkpoints: after the first one, a checkpoint never waits for fresh memory. On a host that pins
// memory slowly, a request that follows at once does not wait for the thread that pins it.

#include "ckpt-memory.h"
#include "common.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <list>
#include <random>
#include <thread>

#define CHECK(x) do { if (!(x)) { printf("FAILED: %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

// memory that takes as long as pinned memory
static std::atomic<int> n_alive { 0 };
static std::atomic<int> n_allocs { 0 };
static std::atomic<bool> no_memory { false };
static std::atomic<int> us_per_mib { 125 }; // 8 GB/s

static ggml_backend_buffer_type_t slow_buft() {
    static ggml_backend_buffer_i iface = {};
    iface.free_buffer = [](ggml_backend_buffer_t b) { free(b->context); n_alive--; };
    iface.get_base    = [](ggml_backend_buffer_t b) { return b->context; };
    static ggml_backend_buffer_type t = {};
    t.iface.get_name      = [](ggml_backend_buffer_type_t) { return "SLOW"; };
    t.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 64; };
    t.iface.is_host       = [](ggml_backend_buffer_type_t) { return true; };
    t.iface.alloc_buffer  = [](ggml_backend_buffer_type_t b, size_t n) -> ggml_backend_buffer_t {
        std::this_thread::sleep_for(std::chrono::microseconds(us_per_mib*(n >> 20)));
        if (no_memory) {
            return nullptr;
        }
        n_allocs++; n_alive++;
        return ggml_backend_buffer_init(b, iface, aligned_alloc(64, (n + 63)/64*64), n);
    };
    return &t;
}

int main() {
    const size_t n = 66*1000*1000 + 12345;

    // normal memory, without a device
    {
        common_ckpt_data d(n);
        memset(d.data(), 1, n);
        CHECK(n_allocs == 0);
    }

    // the server: some requests with two checkpoints each, old ones go
    common_ckpt_memory::set_buffer_type(slow_buft());
    CHECK(n_alive == 0); // the one that was made to measure the time is gone
    n_allocs = 0;
    std::list<common_ckpt_data> live;
    for (int r = 0; r < 12; ++r) {
        common_ckpt_memory::set_busy(true);
        for (int c = 0; c < 2; ++c) {
            live.emplace_back();
            live.back().resize(n - 4*r); // the size changes a little with the text
            memset(live.back().data(), r, live.back().size());
        }
        while (live.size() > 8) {
            live.pop_front();
        }
        // the GPU reads the prompt and writes the answer: nobody pins memory meanwhile
        const int n_before = n_allocs;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(n_allocs == n_before);
        common_ckpt_memory::set_busy(false);
        common_ckpt_memory::wait_prepared(); // until the next request
    }
    auto st = common_ckpt_memory::get_stats();
    printf("24 checkpoints: %zu ready, %zu waited, %zu blocks kept, %d allocated\n", st.n_ready, st.n_new, st.n_kept, (int) n_allocs);
    CHECK(st.n_ready + st.n_new == 24);
    CHECK(st.n_new <= 2); // the first request
    CHECK(st.n_kept <= 4);
    CHECK(st.n_normal == 0);
    CHECK(n_allocs <= 8 + 3 + 4);
    for (auto & d : live) {
        CHECK(d[0] == d[d.size() - 1] && d[0] == d[d.size()/2]);
    }

    // a chat: the first checkpoint of each request is 10 % larger than the others
    live.clear();
    common_ckpt_memory::set_buffer_type(slow_buft());
    for (int r = 0; r < 6; ++r) {
        common_ckpt_memory::set_busy(true);
        for (int c = 0; c < 3; ++c) {
            live.emplace_back(c == 0 ? n + n/10 : n);
        }
        common_ckpt_memory::set_busy(false);
        common_ckpt_memory::wait_prepared();
    }
    st = common_ckpt_memory::get_stats();
    printf("a chat: %zu ready, %zu waited\n", st.n_ready, st.n_new);
    CHECK(st.n_new <= 3 && st.n_ready == 18 - st.n_new); // the first request

    // copy, move, grow, shrink, small data
    {
        common_ckpt_data a = live.front(), b = std::move(a), c(100), e;
        CHECK(b == live.front());
        c = b;
        b.resize(10);
        b.resize(2*n);
        c.clear();
        c.shrink_to_fit();
        e.assign(5, 7);
        CHECK(e[4] == 7);
    }

    // the memory is used up: normal memory takes over
    no_memory = true;
    {
        std::list<common_ckpt_data> many;
        for (int i = 0; i < 8; ++i) {
            many.emplace_back(n);
            memset(many.back().data(), i, n);
        }
    }
    no_memory = false;

    // a host that pins 1 GB/s: 63 ms for a block
    live.clear();
    us_per_mib = 1000;
    // pin-cap: data that is much larger than a checkpoint is never pinned, not for this one and not for the next ones
    {
        const size_t n_large = 300u*1024*1024;
        us_per_mib = 20; // far below the limit, also on a busy machine
        common_ckpt_memory::set_buffer_type(slow_buft());
        n_allocs = 0;
        common_ckpt_memory::set_busy(true);
        common_ckpt_data small(n);
        CHECK(n_allocs == 1);
        for (int i = 0; i < 2; ++i) {
            common_ckpt_data large(n_large);
            large[0] = large[n_large - 1] = 7;
            CHECK(n_allocs == 1);
        }
        common_ckpt_memory::set_busy(false);
        common_ckpt_memory::wait_prepared();
        CHECK(n_allocs == 4 && common_ckpt_memory::get_stats().n_kept == 3 && common_ckpt_memory::get_stats().n_normal == 2);
        common_ckpt_data next(n); // the blocks still have the size of a checkpoint
        CHECK(n_allocs == 4);
        us_per_mib = 1000;
    }
    common_ckpt_memory::set_buffer_type(slow_buft());
    n_allocs = 0;
    for (int r = 0; r < 3; ++r) { // requests without a pause: nobody pins memory, not in them and not between them
        common_ckpt_memory::set_busy(true);
        for (int c = 0; c < 2; ++c) {
            live.emplace_back(n);
            memset(live.back().data(), r, n);
        }
        common_ckpt_memory::set_busy(false);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(n_allocs == 0);
    }
    st = common_ckpt_memory::get_stats();
    CHECK(st.n_normal == 6 && st.n_new == 0 && st.n_ready == 0);
    // a longer pause: the blocks come one by one, each after a pause of its own, and a request stops that
    for (int ms = 0; n_allocs == 0 && ms < 3000; ms += 5) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(n_allocs == 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(n_allocs == 1);
    common_ckpt_memory::set_busy(true);
    live.emplace_back(n);
    std::this_thread::sleep_for(std::chrono::milliseconds(900));
    CHECK(n_allocs == 1);
    common_ckpt_memory::set_busy(false);
    st = common_ckpt_memory::get_stats();
    CHECK(st.n_normal == 6 && st.n_new == 0 && st.n_ready == 1);
    common_ckpt_memory::wait_prepared();
    CHECK(common_ckpt_memory::get_stats().n_kept == 3);
    live.clear();
    us_per_mib = 125;

    // several threads, for the thread checker
    common_ckpt_memory::set_buffer_type(slow_buft());
    std::vector<std::thread> threads;
    std::atomic<int> bad { 0 };
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            std::mt19937 rng(t);
            for (int i = 0; i < 20; ++i) {
                common_ckpt_data d((2 + rng() % 3) << 20);
                memset(d.data(), t, d.size());
                std::this_thread::yield();
                bad += d[rng() % d.size()] != t;
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    CHECK(bad == 0);

    // the end: blocks that are still in use are freed later
    common_ckpt_memory::set_buffer_type(nullptr);
    live.clear();
    CHECK(n_alive == 0);

    // the states of whole chats: memory is only prepared while the server is idle for a while
    const auto wait_for_allocs = [&](int n_want, int ms) {
        for (; n_allocs != n_want && ms > 0; ms -= 5) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return n_allocs == n_want;
    };
    n_allocs = 0;
    common_state_memory::set_buffer_type(slow_buft());
    {
        common_state_data d(n);
        CHECK(!common_state_memory::is_pinned(d.data()));
    }
    common_state_memory::prepare({ n, n/10 });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    common_state_memory::prepare({}); // the next request came early
    CHECK(!wait_for_allocs(1, 1200));
    CHECK(n_allocs == 0);
    common_state_memory::prepare({ n, n/10 });
    CHECK(wait_for_allocs(2, 5000));
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // the thread puts the last block away
    common_state_memory::prepare({});
    {
        // the first chat goes, a small one runs, the first one comes back, and goes again with more text
        common_state_data small(1000), tgt(n), dft(n/10), other(n);
        CHECK(common_state_memory::is_pinned(tgt.data()) && common_state_memory::is_pinned(dft.data()));
        CHECK(!common_state_memory::is_pinned(small.data()) && !common_state_memory::is_pinned(other.data()));
        memset(tgt.data(), 3, tgt.size());
        const uint8_t * ptr = tgt.data();
        common_state_data moved = std::move(tgt);
        CHECK(moved.data() == ptr && moved[n - 1] == 3);
        common_state_data().swap(moved);
        common_state_data again(n + n/8);
        CHECK(again.data() == ptr);
        CHECK(n_allocs == 2);
    }
    // the chat outgrows its block: a new one, and the old one is given back
    common_state_memory::prepare({ 2*n, n/10 });
    CHECK(wait_for_allocs(3, 5000));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(n_alive == 2);
    // the next states have another place: the blocks go, but not beside a request that comes early
    common_state_memory::release();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    common_state_memory::prepare({});
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    CHECK(n_alive == 2);
    common_state_memory::release();
    for (int ms = 5000; n_alive > 0 && ms > 0; ms -= 5) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(n_alive == 0 && n_allocs == 3);
    // no memory: the normal one takes over
    no_memory = true;
    common_state_memory::prepare({ 5*n });
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    {
        common_state_data d(5*n);
        CHECK(!common_state_memory::is_pinned(d.data()));
    }
    no_memory = false;
    // small states below 64 KiB must not spin-loop allocating and dropping a 64 KiB pinned block
    {
        const int before_small = n_allocs;
        common_state_memory::prepare({ 1000 });
        std::this_thread::sleep_for(std::chrono::milliseconds(1300));
        CHECK(n_allocs == before_small);
    }
    common_state_data late(3000);
    common_state_memory::set_buffer_type(nullptr);
    CHECK(n_alive == 0);

    // pin-cap: the state of a long chat, 380 MB. A host that pins fast does so ahead, after a small block that tells how long it takes
    {
        const size_t n_long = 380*1000*1000;
        us_per_mib = 20;
        common_state_memory::set_buffer_type(slow_buft());
        n_allocs = 0;
        common_state_memory::prepare({ n_long, n/10 });
        CHECK(wait_for_allocs(3, 5000));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(n_alive == 2);
        CHECK(common_state_memory::is_pinned(common_state_data(n_long).data()));
        common_state_memory::set_buffer_type(nullptr);
        CHECK(n_alive == 0);

        // a host that needs 1 ms per MiB: three small blocks, then only the small state
        us_per_mib = 1000;
        common_state_memory::set_buffer_type(slow_buft());
        n_allocs = 0;
        common_state_memory::prepare({ n_long, n/10 });
        CHECK(wait_for_allocs(4, 5000));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(n_allocs == 4 && n_alive == 1);
        {
            common_state_data d(n_long);
            CHECK(!common_state_memory::is_pinned(d.data()));
        }
        common_state_memory::prepare({ n_long, n/10 }); // it does not ask again
        std::this_thread::sleep_for(std::chrono::milliseconds(1300));
        CHECK(n_allocs == 4);
        us_per_mib = 125;
        common_state_memory::set_buffer_type(nullptr);
        CHECK(n_alive == 0);
    }
    printf("OK\n");
    return 0;
}
