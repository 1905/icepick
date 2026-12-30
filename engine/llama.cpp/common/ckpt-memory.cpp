#include "ckpt-memory.h"
#include "ckpt-card.h"

#include "common.h"
#include "log.h"
#include "wait-log.h"

#include "ggml-cpp.h"
#include "../ggml/src/ggml-icepick.h"
#include "../ggml/src/ggml-icepick-pin.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>

#if defined(__linux__)
#include <sys/mman.h>
#endif

static constexpr size_t MiB       = 1024*1024;
static constexpr size_t SIZE_MIN  = 1*MiB; // smaller data is not worth it
static constexpr size_t N_PREPARE = 3;     // a request makes two or three checkpoints
static constexpr size_t N_KEEP    = 4;

// How long it takes to pin memory depends on the host: 8 ms for 66 MB on one, 60 ms on another. Meanwhile each thread that needs
// new memory waits, also the one that reads the next request, and a request that follows at once came up to 150 ms later.
// Above this limit normal memory is faster than to pin new memory. Then memory is only pinned in a pause that is ten times as long
static constexpr float  SLOW_PIN   = 0.3f; // ms per MiB
static constexpr int    PAUSE_PINS = 10;
static constexpr size_t SIZE_PROBE = 8*MiB;
static constexpr size_t SIZE_MAX_PIN = ICEPICK_PIN_CAP; // pin-cap, see ggml-icepick-pin.h

static std::atomic<float> pin_ms { 0.0f }; // per MiB, 0: not measured

static bool pin_is_slow() {
    return pin_ms > SLOW_PIN;
}

// how long nobody may have asked for anything before a block of this size is pinned
static std::chrono::milliseconds pin_pause(size_t size) {
    return std::chrono::milliseconds(pin_is_slow() ? (int64_t) (PAUSE_PINS*pin_ms*size/MiB) : 0);
}

namespace {
struct block {
    ggml_backend_buffer_ptr buf;
    void * ptr  = nullptr;
    size_t size = 0;
};

struct store {
    std::mutex              mutex;
    std::condition_variable changed;

    ggml_backend_buffer_type_t buft = nullptr;
    std::vector<block>                kept; // the oldest one first
    std::unordered_map<void *, block> used;

    size_t      size_next = 0;     // prepare blocks of this size
    bool        preparing = false; // the thread makes a block right now
    bool        failed    = false; // no more memory, do not try again
    bool        busy      = false; // see set_busy
    std::thread thread;
    std::chrono::steady_clock::time_point t_active; // the last request, or the last block that was pinned
    common_ckpt_memory::stats stats;

    static bool fits(size_t size_block, size_t size) { return size_block >= size && size_block <= size + size/4; }
    static bool fits(const block & b, size_t size) { return fits(b.size, size); }

    // The first checkpoint of a request that follows in a chat has 70 MiB, the later ones 63 MiB. The larger blocks are good for both
    void expect(size_t size, size_t size_block) {
        static const bool last_size = icepick_off("ckpt-size");
        if (last_size || !fits(size_next, size)) {
            size_next = size_block;
        }
        changed.notify_all();
    }

    bool wants_block() const {
        return buft != nullptr && size_next > 0 && !failed && !busy &&
            (size_t) std::count_if(kept.begin(), kept.end(), [&](const block & b) { return fits(b, size_next); }) < N_PREPARE;
    }
};
}

// never destroyed: data can be freed at the very end of the process
static store & get_store() {
    static store * s = new store;
    return *s;
}

static block new_block(ggml_backend_buffer_type_t buft, size_t size) {
    static const bool measure = !icepick_off("pin-pause");
    const common_wait::scope scope(common_wait::PIN);
    const auto t_start = std::chrono::steady_clock::now();
    block b;
    b.buf.reset(ggml_backend_buft_alloc_buffer(buft, size));
    if (b.buf) {
        if (measure && size >= SIZE_PROBE) {
            // one slow block can be bad luck, other threads pin memory too
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_start).count()*MiB/size;
            pin_ms = pin_ms > 0.0f ? 0.75f*pin_ms + 0.25f*ms : ms;
        }
        b.ptr  = ggml_backend_buffer_get_base(b.buf.get());
        b.size = size;
    }
    return b;
}

static void prepare_loop(store & s) {
    std::unique_lock<std::mutex> lock(s.mutex);
    while (true) {
        s.changed.wait(lock, [&]() { return s.buft == nullptr || s.wants_block(); });
        if (s.buft == nullptr) {
            return;
        }
        const size_t size = s.size_next;
        const auto t_pin = s.t_active + pin_pause(size);
        if (std::chrono::steady_clock::now() < t_pin) {
            s.changed.wait_until(lock, t_pin);
            continue;
        }
        ggml_backend_buffer_type_t buft = s.buft;
        s.preparing = true;
        lock.unlock();
        block b = new_block(buft, size);
        lock.lock();
        s.preparing = false;
        s.t_active  = std::chrono::steady_clock::now();
        if (b.ptr != nullptr) {
            s.kept.push_back(std::move(b));
        } else {
            s.failed = true;
        }
        s.changed.notify_all();
    }
}

// Normal memory for a checkpoint or a state. Large pages: 10 ms and not 33 ms to fill 66 MB for the first time
static void * new_normal(size_t size) {
    void * ptr = common_no_init_allocator<uint8_t>().allocate(size);
#if defined(__linux__)
    static const bool off = icepick_off("big-pages");
    if (off) {
        return ptr;
    }
    const uintptr_t start = ((uintptr_t) ptr + 4095)/4096*4096;
    madvise((void *) start, (uintptr_t) ptr + size - start, MADV_HUGEPAGE); // only a wish
#endif
    return ptr;
}

static void free_normal(void * ptr, size_t size) {
    const common_wait::scope scope(common_wait::FREE);
    if (!common_card_memory::free_later(ptr, size)) {
        common_no_init_allocator<uint8_t>().deallocate((uint8_t *) ptr, size);
    }
}

// card-spare: the host memory behind the pages of ckpt-card. The thread fills it when the device has no room left, and most of that time went
// into pages of the system that are touched for the first time (64 MB: 16,000 of them). With short requests one after the other the room did
// not come back in time, and two of three requests waited 25 ms. So the blocks of old checkpoints are used again.
namespace {
struct spare_store {
    static constexpr size_t N_SPARE = 4;

    std::mutex mutex;
    std::vector<std::pair<void *, size_t>> blocks; // free ones, the newest at the end
    std::unordered_map<void *, size_t>     used;   // their real sizes
};
}

static spare_store & get_spare_store() {
    static spare_store * s = new spare_store; // never destroyed, as the store above
    return *s;
}

static void * allocate_spare(size_t size) {
    static const bool off = icepick_off("card-spare");
    if (off || size < SIZE_MIN) {
        return common_no_init_allocator<uint8_t>().allocate(size);
    }
    spare_store & s = get_spare_store();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = std::find_if(s.blocks.rbegin(), s.blocks.rend(), [&](const auto & b) { return b.second >= size && b.second <= size + size/4; });
        if (it != s.blocks.rend()) {
            const auto b = *it;
            s.blocks.erase(std::next(it).base());
            s.used.insert(b);
            return b.first;
        }
    }
    const size_t real = (size + MiB - 1)/MiB*MiB;
    void * ptr = common_no_init_allocator<uint8_t>().allocate(real);
    std::lock_guard<std::mutex> lock(s.mutex);
    s.used.emplace(ptr, real);
    return ptr;
}

// false: not one of these blocks
static bool deallocate_spare(void * ptr) {
    spare_store & s = get_spare_store();
    std::pair<void *, size_t> old = { nullptr, 0 };
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.used.find(ptr);
        if (it == s.used.end()) {
            return false;
        }
        s.blocks.push_back(*it);
        s.used.erase(it);
        if (s.blocks.size() > spare_store::N_SPARE) {
            old = s.blocks.front();
            s.blocks.erase(s.blocks.begin());
        }
    }
    if (old.first) {
        free_normal(old.first, old.second);
    }
    return true;
}

static void clear_spare() {
    spare_store & s = get_spare_store();
    std::vector<std::pair<void *, size_t>> blocks;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        blocks.swap(s.blocks);
    }
    for (const auto & b : blocks) {
        free_normal(b.first, b.second);
    }
}

void * common_ckpt_memory::allocate(size_t size) {
    if (common_card_memory::untouched::on()) {
        return allocate_spare(size);
    }
    store & s = get_store();
    block res;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        if (s.buft == nullptr || size < SIZE_MIN) {
            lock.unlock();
            return common_no_init_allocator<uint8_t>().allocate(size);
        }
        // pin-cap: larger than any checkpoint should be. Nobody waits until it is pinned, and the thread does not prepare three more of this size
        if (size > SIZE_MAX_PIN && !icepick_pin_cap_off()) {
            s.stats.n_normal++;
            lock.unlock();
            return new_normal(size);
        }
        // the newest one that fits, its memory is the most likely one to be in the caches
        const auto it = std::find_if(s.kept.rbegin(), s.kept.rend(), [&](const block & b) { return s.fits(b, size); });
        if (it != s.kept.rend()) {
            res = std::move(*it);
            s.kept.erase(std::next(it).base());
            s.stats.n_ready++;
        }
    }
    const size_t size_block = (size + MiB - 1)/MiB*MiB;
    if (res.ptr == nullptr) {
        ggml_backend_buffer_type_t buft = nullptr;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            if (pin_is_slow()) {
                s.stats.n_normal++;
                s.expect(size, size_block);
                return new_normal(size);
            }
            buft = s.buft;
            s.stats.n_new++;
        }
        if (buft != nullptr) {
            res = new_block(buft, size_block);
        }
        if (res.ptr == nullptr) {
            return common_no_init_allocator<uint8_t>().allocate(size);
        }
    }
    void * ptr = res.ptr;
    std::lock_guard<std::mutex> lock(s.mutex);
    s.used.emplace(ptr, std::move(res));
    s.expect(size, size_block);
    return ptr;
}

void common_ckpt_memory::deallocate(void * ptr, size_t size) {
    if (deallocate_spare(ptr)) {
        return;
    }
    store & s = get_store();
    std::vector<block> drop; // freed without the lock
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.used.find(ptr);
        if (it != s.used.end()) {
            if (s.buft != nullptr) {
                s.kept.push_back(std::move(it->second));
            } else {
                drop.push_back(std::move(it->second));
            }
            s.used.erase(it);
            while (s.kept.size() > N_KEEP) {
                // a block of another size, else the oldest one
                auto old = std::find_if(s.kept.begin(), s.kept.end(), [&](const block & b) { return !s.fits(b, s.size_next); });
                old = old == s.kept.end() ? s.kept.begin() : old;
                drop.push_back(std::move(*old));
                s.kept.erase(old);
            }
            return;
        }
    }
    free_normal(ptr, size);
}

void common_ckpt_memory::set_buffer_type(ggml_backend_buffer_type_t buft) {
    clear_spare();

    static const bool off = icepick_off("ckpt-store");
    store & s = get_store();

    std::vector<block> drop;
    std::thread thread;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.buft = nullptr;
        drop.swap(s.kept);
        thread.swap(s.thread);
        s.changed.notify_all();
    }
    if (thread.joinable()) {
        thread.join();
    }
    drop.clear();

    pin_ms = 0.0f;
    if (buft != nullptr && !off && !icepick_off("pin-pause")) {
        new_block(buft, SIZE_PROBE);
    }

    std::lock_guard<std::mutex> lock(s.mutex);
    // a block that the thread finished after the swap
    drop.swap(s.kept);
    s.size_next = 0;
    s.failed    = false;
    s.stats     = {};
    if (buft != nullptr && !off) {
        LOG_INF("%s: checkpoints use memory of %s that is prepared ahead%s, %.2f ms per MiB\n", __func__, ggml_backend_buft_name(buft),
                pin_is_slow() ? ", only in pauses" : "", (double) pin_ms);
        s.t_active = std::chrono::steady_clock::now();
        s.buft   = buft;
        s.thread = std::thread(prepare_loop, std::ref(s));
    }
}

void common_ckpt_memory::set_busy(bool busy) {
    store & s = get_store();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.busy != busy) {
        s.busy     = busy;
        s.t_active = std::chrono::steady_clock::now();
        s.changed.notify_all();
    }
}

common_ckpt_memory::stats common_ckpt_memory::get_stats() {
    store & s = get_store();
    std::lock_guard<std::mutex> lock(s.mutex);
    stats res  = s.stats;
    res.n_kept = s.kept.size();
    return res;
}

void common_ckpt_memory::wait_prepared() {
    store & s = get_store();
    std::unique_lock<std::mutex> lock(s.mutex);
    s.changed.wait(lock, [&]() { return !s.preparing && !s.wants_block(); });
}

// ---- the states of whole chats

static constexpr auto   STATE_PAUSE = std::chrono::seconds(1);
static constexpr size_t STATE_KEEP  = 4; // blocks: the target and the draft state of two chats

namespace {
struct state_store {
    std::mutex              mutex;
    std::condition_variable changed;

    ggml_backend_buffer_type_t buft = nullptr;
    std::vector<block>                      ready;
    std::unordered_map<const void *, block> used;

    std::vector<size_t> wanted;         // the largest one first
    uint64_t            n_prepare = 0;  // calls of prepare() and release()
    bool                failed    = false;
    bool                unwanted  = false; // see release()
    bool                measured  = false; // just now, for the next large block. The same host took 0.4 ms per MiB and 4.7 some minutes later
    bool                slow      = false; // pin-cap: this host pins memory slowly, so no large blocks
    std::thread         thread;

    // a block that is much too large is kept for a larger state
    static bool fits(const block & b, size_t size) { return b.size >= size && b.size/4 <= size; }

    // the wanted size without a block, or 0. rest: the blocks that nobody wants
    size_t missing(std::vector<size_t> & rest) const {
        rest.clear();
        for (size_t i = 0; i < ready.size(); ++i) {
            rest.push_back(i);
        }
        size_t res = 0;
        for (const size_t size : wanted) {
            const auto it = std::find_if(rest.begin(), rest.end(), [&](size_t i) { return fits(ready[i], size); });
            if (it != rest.end()) {
                rest.erase(it);
            } else {
                res = std::max(res, size);
            }
        }
        return failed ? 0 : res;
    }

    void drop_large() {
        wanted.erase(std::remove_if(wanted.begin(), wanted.end(), [](size_t n) { return n > SIZE_MAX_PIN; }), wanted.end());
    }

    bool has_work() const {
        std::vector<size_t> rest;
        return (!wanted.empty() || unwanted) && (missing(rest) > 0 || !rest.empty());
    }
};
}

// never destroyed, as the other one
static state_store & get_state_store() {
    static state_store * s = new state_store;
    return *s;
}

static void prepare_states(state_store & s) {
    uint64_t n_paused = 0;
    std::unique_lock<std::mutex> lock(s.mutex);
    while (true) {
        s.changed.wait(lock, [&]() { return s.buft == nullptr || s.has_work(); });
        const uint64_t n = s.n_prepare;
        if (s.buft != nullptr && n != n_paused && s.changed.wait_for(lock, STATE_PAUSE, [&]() { return s.buft == nullptr || s.n_prepare != n; })) {
            continue;
        }
        if (s.buft == nullptr) {
            return;
        }
        n_paused = n; // the next block of the same call follows at once
        // first give back what nobody wants, then make one block with room for a longer chat
        std::vector<size_t> rest;
        const size_t size = s.missing(rest);
        std::vector<block> drop;
        for (auto it = rest.rbegin(); it != rest.rend(); ++it) {
            drop.push_back(std::move(s.ready[*it]));
            s.ready.erase(s.ready.begin() + *it);
        }
        ggml_backend_buffer_type_t buft = s.buft;
        const bool measure = size > SIZE_MAX_PIN && !s.measured && !icepick_pin_cap_off();
        lock.unlock();
        drop.clear();
        if (measure) {
            // a request that comes now would wait for the lock of the driver until a large block is pinned
            const bool slow = icepick_pins_slowly([&](int) {
                const auto t_start = std::chrono::steady_clock::now();
                const block probe = new_block(buft, ICEPICK_PIN_PROBE);
                return probe.buf ? std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_start).count() : 0.0f;
            });
            lock.lock();
            s.measured = true;
            s.slow     = slow;
            if (slow) {
                LOG_INF("%s: this host pins memory slowly, the states of long chats use normal memory\n", __func__);
                s.drop_large();
            }
            continue; // the server may have work by now
        }
        block b;
        if (size > 0) {
            b = new_block(buft, (size + size/4 + 65535)/65536*65536);
        }
        lock.lock();
        s.measured = false;
        if (b.ptr != nullptr) {
            s.ready.push_back(std::move(b));
        } else if (size > 0) {
            s.failed = true;
        }
    }
}

void * common_state_memory::allocate(size_t size) {
    if (common_card_memory::untouched::on()) {
        return common_no_init_allocator<uint8_t>().allocate(size);
    }
    state_store & s = get_state_store();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        auto best = s.ready.end();
        for (auto it = s.ready.begin(); it != s.ready.end(); ++it) {
            if (s.fits(*it, size) && (best == s.ready.end() || it->size < best->size)) {
                best = it;
            }
        }
        if (best != s.ready.end()) {
            void * ptr = best->ptr;
            s.used.emplace(ptr, std::move(*best));
            s.ready.erase(best);
            return ptr;
        }
    }
    return size < SIZE_MIN ? common_no_init_allocator<uint8_t>().allocate(size) : new_normal(size);
}

void common_state_memory::deallocate(void * ptr, size_t size) {
    state_store & s = get_state_store();
    block drop; // freed without the lock
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.used.find(ptr);
        if (it != s.used.end()) {
            if (s.buft != nullptr && s.ready.size() < STATE_KEEP) {
                s.ready.push_back(std::move(it->second));
            } else {
                drop = std::move(it->second);
            }
            s.used.erase(it);
            return;
        }
    }
    free_normal(ptr, size);
}

bool common_state_memory::is_pinned(const void * ptr) {
    state_store & s = get_state_store();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.used.count(ptr) > 0;
}

void common_state_memory::set_buffer_type(ggml_backend_buffer_type_t buft) {
    static const bool off = icepick_off("state-ahead");
    state_store & s = get_state_store();

    std::thread thread;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        s.buft = nullptr;
        thread.swap(s.thread);
        s.changed.notify_all();
    }
    if (thread.joinable()) {
        thread.join();
    }

    std::vector<block> drop;
    std::lock_guard<std::mutex> lock(s.mutex);
    drop.swap(s.ready);
    s.wanted.clear();
    s.failed   = false;
    s.unwanted = false;
    s.measured = false;
    s.slow     = false;
    if (buft != nullptr && !off) {
        s.buft   = buft;
        s.thread = std::thread(prepare_states, std::ref(s));
    }
}

void common_state_memory::prepare(const std::vector<size_t> & sizes) {
    state_store & s = get_state_store();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.wanted   = sizes;
    s.unwanted = false;
    // blocks are rounded up to 64 KiB and fits() checks b.size/4 <= size; small states stay in normal memory
    s.wanted.erase(std::remove_if(s.wanted.begin(), s.wanted.end(), [](size_t n) { return n < 65536; }), s.wanted.end());
    if (s.slow) {
        s.drop_large();
    }
    std::sort(s.wanted.rbegin(), s.wanted.rend());
    s.n_prepare++;
    s.changed.notify_all();
}

void common_state_memory::release() {
    state_store & s = get_state_store();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.wanted.clear();
    s.unwanted = true;
    s.n_prepare++;
    s.changed.notify_all();
}
