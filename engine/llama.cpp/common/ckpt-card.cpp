#include "ckpt-card.h"

#include "common.h"
#include "log.h"
#include "wait-log.h"

#include "ggml-cpp.h"
#include "../ggml/src/ggml-icepick.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <thread>

#if defined(__linux__)
#include <sys/mman.h>
#endif

static constexpr size_t MiB    = 1024*1024;
static constexpr size_t KEEP   = 768*MiB;  // for the graphs. The state before a copy of text (ckpt-gpu) has its memory before (ckpt-first)
static constexpr size_t LOW    = 384*MiB;  // with less free memory than this the device gets a piece back
static constexpr size_t MAX    = 4608*MiB;
static constexpr size_t PIECE  = 32;       // pages of a piece, the first one has the rest too
static constexpr size_t N_ROWS = 64;       // rows of the draft state that are on their way
static constexpr size_t ROW    = 64*1024;

struct common_card_image::impl {
    uint8_t * host = nullptr;
    size_t    size = 0;
    std::vector<int>                       pages;  // -1: this part is in host memory
    std::vector<std::pair<size_t, size_t>> ranges; // offset and size of the tensors, in this order
    size_t n_card   = 0;     // pages on the device
    size_t i_first  = 0;     // no page before it is on the device
    int    held     = 0;     // somebody reads the pages
    bool   complete = false; // the copies to the device are done
    bool   moving   = false; // the thread copies a page of it
    bool   urgent   = false; // see to_host()
};

using image = common_card_image::impl;

namespace {
struct card {
    std::mutex              mutex;
    std::condition_variable changed;

    std::vector<ggml_backend_buffer_ptr> bufs; // the pieces
    ggml_context_ptr        ctx;
    ggml_backend_ptr        backend; // a queue of its own, for the thread
    ggml_backend_buffer_ptr buf_pin;
    uint8_t *               pin = nullptr; // one page, then the rows

    size_t                     page = 0;
    std::vector<ggml_tensor *> pages;
    std::vector<int>           free;
    std::vector<int>           limbo; // free, but a copy to them can still be queued
    std::list<image *>         images; // the oldest one first, only those with pages on the device
    std::vector<uint8_t *>     rows;
    std::vector<std::pair<void *, size_t>> trash; // see free_later()

    ggml_backend_dev_t dev = nullptr;
    size_t n_keep  = 0;     // the pages from here on belong to the piece that goes back to the device
    size_t n_out   = 0;     // so many of them are not used any more
    bool   queued  = false; // copies from or to pages can still be in a queue
    bool   reads   = false; // copies from pages can still be in a queue
    bool   check   = false; // look at the free memory of the device
    bool   working = false; // the thread does something of these without the lock

    size_t n_ckpt  = 0; // pages of the largest checkpoint
    size_t n_state = 0; // pages of the state of the chat
    size_t n_wanted = 0; // a request waits until so many pages are free
    bool   busy    = false;
    bool   stop    = false;
    std::atomic<bool> is_active { false };
    std::thread thread;
    common_card_memory::stats stats;

    void put_free(std::vector<int> & list, int page) {
        if ((size_t) page < n_keep) {
            list.push_back(page);
        } else {
            n_out++;
        }
    }

    // begin with the last piece, the first one stays
    void begin_piece() {
        n_keep = pages.size() - PIECE;
        n_out  = 0;
        for (auto * list : { &free, &limbo }) {
            const auto it = std::partition(list->begin(), list->end(), [&](int page) { return (size_t) page < n_keep; });
            n_out += list->end() - it;
            list->erase(it, list->end());
        }
    }

    bool piece_is_empty() const {
        return n_keep < pages.size() && n_out == pages.size() - n_keep && !queued && !busy;
    }

    // the page that goes to the host next
    image * next() const {
        if (n_keep < pages.size() && !busy) {
            for (image * im : images) {
                if (im->complete && !im->held && std::any_of(im->pages.begin(), im->pages.end(), [&](int page) { return page >= (int) n_keep; })) {
                    return im;
                }
            }
        }
        for (image * im : images) {
            if (im->urgent && im->complete && !im->held) {
                return im;
            }
        }
        const size_t low  = 3*n_ckpt; // a request makes two or three checkpoints
        const size_t want = std::min(busy ? low : low + n_state, n_keep/2);
        if (free.size() + limbo.size() >= want && free.size() >= n_wanted) {
            return nullptr;
        }
        for (image * im : images) {
            if (im->complete && !im->held) {
                return im;
            }
        }
        return nullptr;
    }
};
}

// never destroyed: data can be freed at the very end of the process
static card & get_card() {
    static card * c = new card;
    return *c;
}

static void free_now(void * ptr, size_t size) {
#if defined(__linux__)
    // in steps: a thread that needs new memory waits for the end of a step
    const uintptr_t end = ((uintptr_t) ptr + size)/4096*4096;
    for (uintptr_t p = ((uintptr_t) ptr + 4095)/4096*4096; p < end; p += 8*MiB) {
        madvise((void *) p, std::min<size_t>(8*MiB, end - p), MADV_DONTNEED);
    }
#endif
    common_no_init_allocator<uint8_t>().deallocate((uint8_t *) ptr, size);
}

// the device has little free memory: give a piece back
static void check_memory(card & c, std::unique_lock<std::mutex> & lock) {
    c.check = false;
    size_t free  = 0;
    size_t total = 0;
    c.working = true;
    lock.unlock();
    ggml_backend_dev_memory(c.dev, &free, &total);
    lock.lock();
    c.working = false;
    c.stats.min_free = std::min(c.stats.min_free, free);
    if (free < LOW && c.n_keep == c.pages.size() && c.bufs.size() > 1) {
        LOG_WRN("ckpt-card: only %zu MiB of the device are free, %zu MiB go back to it\n", free/MiB, PIECE*c.page/MiB);
        c.begin_piece();
    }
}

static void move_pages(card & c) {
    std::unique_lock<std::mutex> lock(c.mutex);
    while (true) {
        image * im = nullptr;
        c.changed.wait(lock, [&]() { return c.stop || !c.trash.empty() || (c.check && !c.busy) || c.piece_is_empty() || (im = c.next()) != nullptr; });
        if (c.stop) {
            return;
        }
        if (!c.trash.empty()) {
            const auto [ptr, size] = c.trash.back();
            c.trash.pop_back();
            c.working = true;
            lock.unlock();
            free_now(ptr, size);
            lock.lock();
            c.working = false;
            c.stats.n_freed++;
            c.changed.notify_all();
            continue;
        }
        if (c.piece_is_empty()) {
            c.pages.resize(c.n_keep);
            c.stats.n_given += PIECE;
            ggml_backend_buffer_ptr buf = std::move(c.bufs.back());
            c.bufs.pop_back();
            c.working = true;
            lock.unlock();
            buf.reset();
            lock.lock();
            c.working = false;
            c.check = true; // is it enough?
            c.changed.notify_all();
            continue;
        }
        if (c.check && !c.busy) {
            check_memory(c, lock);
            c.changed.notify_all();
            continue;
        }
        size_t i = im->i_first;
        while (im->pages[i] < 0) {
            i++;
        }
        im->i_first = i;
        if (c.n_keep < c.pages.size() && !c.busy && !im->urgent) {
            // any page of the piece, the others can stay
            const auto it = std::find_if(im->pages.begin(), im->pages.end(), [&](int page) { return page >= (int) c.n_keep; });
            i = it != im->pages.end() ? it - im->pages.begin() : i;
        }
        const int    page  = im->pages[i];
        const size_t start = i*c.page;
        const size_t end   = std::min(start + c.page, im->size);
        im->moving = true;
        lock.unlock();

        ggml_backend_tensor_get_async(c.backend.get(), c.pages[page], c.pin, 0, end - start);
        ggml_backend_synchronize(c.backend.get());
        auto it = std::upper_bound(im->ranges.begin(), im->ranges.end(), start, [](size_t pos, const auto & r) { return pos < r.first + r.second; });
        for (; it != im->ranges.end() && it->first < end; ++it) {
            const size_t a = std::max(it->first, start);
            const size_t b = std::min(it->first + it->second, end);
            memcpy(im->host + a, c.pin + (a - start), b - a);
        }

        lock.lock();
        im->moving = false;
        if (im->held == 0) { // else it is used from the device right now, and moved again later
            im->pages[i] = -1;
            im->n_card--;
            c.put_free(c.free, page);
            c.stats.n_moved++;
            if (im->n_card == 0) {
                c.images.remove(im);
            }
        }
        c.changed.notify_all();
    }
}

static size_t env_size(const char * name, size_t res) {
    const char * s = getenv(name);
    return s ? strtoull(s, nullptr, 10) : res;
}

bool common_card_memory::start(ggml_backend_dev_t dev) {
    card & c = get_card();
    GGML_ASSERT(c.pages.empty());
    if (icepick_off("ckpt-card") || dev == nullptr || ggml_backend_dev_host_buffer_type(dev) == nullptr) {
        return false;
    }
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);

    // the two variables are for tests
    const size_t page = env_size("ICEPICK_CARD_PAGE_KIB", 8*1024)*1024;
    const size_t size = env_size("ICEPICK_CARD_KIB", std::min(free > KEEP ? free - KEEP : 0, MAX)/1024)*1024;
    const size_t n    = size/page;
    if (n < PIECE) {
        LOG_WRN("%s: no room for states on the device, %zu MiB are free\n", __func__, free/MiB);
        return false;
    }
    size_t n_pages = 0;
    while (n_pages < n) {
        const size_t n_piece = n_pages == 0 ? PIECE + n % PIECE : PIECE;
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), n_piece*page));
        if (!buf) {
            break;
        }
        c.bufs.push_back(std::move(buf));
        n_pages += n_piece;
    }
    c.buf_pin.reset(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), page + N_ROWS*ROW));
    c.backend.reset(ggml_backend_dev_init(dev, nullptr));
    if (c.bufs.empty() || !c.buf_pin || !c.backend) {
        LOG_WRN("%s: failed to allocate %zu MiB on the device for states\n", __func__, n*page/MiB);
        c.bufs.clear();
        c.buf_pin.reset();
        c.backend.reset();
        return false;
    }
    c.pin = (uint8_t *) ggml_backend_buffer_get_base(c.buf_pin.get());
    c.ctx.reset(ggml_init({ /*.mem_size =*/ n*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true }));
    for (auto & buf : c.bufs) {
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        for (size_t i = 0, n_piece = c.pages.empty() ? PIECE + n % PIECE : PIECE; i < n_piece; ++i) {
            ggml_tensor * t = ggml_new_tensor_1d(c.ctx.get(), GGML_TYPE_I8, page);
            ggml_backend_tensor_alloc(buf.get(), t, base + i*page);
            c.pages.push_back(t);
        }
    }
    for (size_t i = n_pages; i-- > 0; ) {
        c.free.push_back((int) i);
    }
    for (size_t i = 0; i < N_ROWS; ++i) {
        c.rows.push_back(c.pin + page + i*ROW);
    }
    c.page    = page;
    c.n_ckpt  = 0;
    c.n_state = 0;
    c.busy    = false;
    c.stop    = false;
    c.stats   = {};
    c.stats.min_free = free - std::min(free, n_pages*page);
    c.dev     = dev;
    c.n_keep  = n_pages;
    c.n_out   = 0;
    c.queued  = false;
    c.reads   = false;
    c.check   = false;
    c.is_active = true;
    c.thread  = std::thread(move_pages, std::ref(c));
    LOG_INF("%s: %zu MiB on the device keep the checkpoints and the last chat, %zu MiB stay free\n", __func__, n_pages*page/MiB, (free - std::min(free, n_pages*page))/MiB);
    return true;
}

void common_card_memory::stop() {
    card & c = get_card();
    if (c.pages.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        c.stop = true;
        c.changed.notify_all();
    }
    c.thread.join();
    for (image * im : c.images) { // the contexts are gone, nobody reads them again
        im->pages.clear();
        im->n_card = 0;
    }
    c.images.clear();
    for (const auto & [ptr, size] : c.trash) {
        free_now(ptr, size);
    }
    c.trash.clear();
    LOG_INF("%s: %zu states were saved on the device, %zu found no room, %zu pages went to the host, %zu back to the device, "
            "at least %zu MiB of the device were free\n", __func__, c.stats.n_saved, c.stats.n_full, c.stats.n_moved, c.stats.n_given, c.stats.min_free/MiB);
    c.is_active = false;
    c.pages.clear();
    c.free.clear();
    c.limbo.clear();
    c.rows.clear();
    c.ctx.reset();
    c.bufs.clear();
    c.buf_pin.reset();
    c.backend.reset();
}

bool common_card_memory::active() {
    return get_card().is_active;
}

void common_card_memory::set_busy(bool busy) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (c.busy != busy) {
        c.busy  = busy;
        c.check = !busy;
        c.changed.notify_all();
    }
}

void common_card_memory::set_state_size(size_t size) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.n_state = c.page ? (size + c.page - 1)/c.page : 0;
    c.changed.notify_all();
}

bool common_card_memory::is_large(size_t size) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    return !c.pages.empty() && size >= c.page/16;
}

void common_card_memory::set_ckpt_size(size_t size_a, size_t size_b) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (c.page) {
        c.n_ckpt = std::max(c.n_ckpt, (size_a + c.page - 1)/c.page + (size_b + c.page - 1)/c.page);
    }
}

bool common_card_memory::reads_queued() {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    return c.reads;
}

void common_card_memory::reads_done() {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.reads = false;
}

bool common_card_memory::can_hold(size_t size_a, size_t size_b) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (c.pages.empty()) {
        return false;
    }
    const bool res = (size_a + c.page - 1)/c.page + (size_b + c.page - 1)/c.page <= c.free.size();
    c.stats.n_full += !res;
    return res;
}

bool common_card_memory::make_room(size_t size_a, size_t size_b) {
    static const bool off = icepick_off("card-spare");
    if (off) {
        return can_hold(size_a, size_b);
    }
    card & c = get_card();
    std::unique_lock<std::mutex> lock(c.mutex);
    if (c.pages.empty()) {
        return false;
    }
    const size_t n = (size_a + c.page - 1)/c.page + (size_b + c.page - 1)/c.page;
    if (n <= c.free.size()) {
        return true;
    }
    size_t n_can = c.free.size();
    for (const image * im : c.images) {
        n_can += im->complete && !im->held ? im->n_card : 0;
    }
    bool res = false;
    if (n <= n_can && n <= c.n_keep) {
        const common_wait::scope scope(common_wait::PAGES);
        c.n_wanted = n;
        c.changed.notify_all();
        res = c.changed.wait_for(lock, std::chrono::milliseconds(50), [&]() { return c.free.size() >= n; });
        c.n_wanted = 0;
    }
    c.stats.n_full += !res;
    return res;
}

bool common_card_memory::always_holds(size_t size_a, size_t size_b) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    return !c.pages.empty() && (size_a + c.page - 1)/c.page + (size_b + c.page - 1)/c.page <= c.n_keep/2;
}

void common_card_memory::complete_all() {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    for (image * im : c.images) {
        im->complete = true;
    }
    c.free.insert(c.free.end(), c.limbo.begin(), c.limbo.end());
    c.limbo.clear();
    c.queued = false;
    c.reads  = false;
    c.changed.notify_all();
}

bool common_card_memory::free_later(void * ptr, size_t size) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (size < MiB || c.pages.empty() || c.stop) {
        return false;
    }
    c.trash.emplace_back(ptr, size);
    c.changed.notify_all();
    return true;
}

uint8_t * common_card_memory::row_alloc(size_t size) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (size > ROW || c.rows.empty()) {
        return nullptr;
    }
    uint8_t * res = c.rows.back();
    c.rows.pop_back();
    return res;
}

void common_card_memory::row_free(uint8_t * ptr) {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.rows.push_back(ptr);
}

common_card_memory::stats common_card_memory::get_stats() {
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    stats res = c.stats;
    res.n_pages  = c.pages.size();
    res.n_free   = c.free.size();
    res.n_images = c.images.size();
    return res;
}

void common_card_memory::wait_idle() {
    card & c = get_card();
    std::unique_lock<std::mutex> lock(c.mutex);
    c.changed.wait(lock, [&]() {
        return c.next() == nullptr && c.trash.empty() && !c.check && !c.working && !c.piece_is_empty() && std::none_of(c.images.begin(), c.images.end(), [](const image * im) { return im->moving; });
    });
}

static thread_local bool is_untouched = false;

common_card_memory::untouched::untouched(bool on) : before(is_untouched) { is_untouched = on; }
common_card_memory::untouched::~untouched() { is_untouched = before; }
bool common_card_memory::untouched::on() { return is_untouched; }

// ---- one state

common_card_image & common_card_image::operator=(common_card_image && other) noexcept {
    if (this != &other) {
        reset();
        im = other.im;
        other.im = nullptr;
    }
    return *this;
}

bool common_card_image::on_card() const {
    if (im == nullptr) {
        return false;
    }
    card & c = get_card();
    std::lock_guard<std::mutex> lock(c.mutex);
    return im->n_card > 0;
}

void common_card_image::reset() {
    if (im == nullptr) {
        return;
    }
    card & c = get_card();
    {
        std::unique_lock<std::mutex> lock(c.mutex);
        im->held++; // no new page
        if (im->moving) {
            const common_wait::scope scope(common_wait::PAGES);
            c.changed.wait(lock, [&]() { return !im->moving; });
        }
        for (const int page : im->pages) {
            if (page >= 0) {
                c.put_free(im->complete ? c.free : c.limbo, page);
            }
        }
        c.images.remove(im);
        c.changed.notify_all();
    }
    delete im;
    im = nullptr;
}

bool common_card_image::save(llama_context * ctx, uint8_t * host, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    reset();
    card & c = get_card();
    std::vector<ggml_tensor *> tensors;
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        const size_t n = c.pages.empty() ? 0 : (size + c.page - 1)/c.page;
        if (n == 0 || n > c.free.size()) {
            return false;
        }
        im = new impl;
        im->host   = host;
        im->size   = size;
        im->n_card = n;
        for (size_t i = 0; i < n; ++i) {
            im->pages.push_back(c.free.back());
            tensors.push_back(c.pages[c.free.back()]);
            c.free.pop_back();
        }
        if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
            c.n_ckpt = std::max(c.n_ckpt, n);
        }
        c.images.push_back(im);
        c.queued = true;
        c.stats.n_saved++;
        c.changed.notify_all();
    }
    // it is not complete, so the thread leaves it alone
    const llama_state_pages pages = { c.page, tensors.data(), tensors.size() };
    const auto add = [](size_t offset, size_t n, void * data) { ((image *) data)->ranges.emplace_back(offset, n); };
    if (llama_state_seq_get_data_paged(ctx, host, size, seq_id, flags, &pages, add, im) != size) {
        reset();
        return false;
    }
    return true;
}

size_t common_card_image::load(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, bool wait) const {
    card & c = get_card();
    std::vector<ggml_tensor *> tensors;
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        im->held++;
        for (const int page : im->pages) {
            tensors.push_back(page >= 0 ? c.pages[page] : nullptr);
        }
    }
    const llama_state_pages pages = { c.page, tensors.data(), tensors.size() };
    const size_t res = llama_state_seq_set_data_paged(ctx, im->host, im->size, seq_id, flags, &pages);
    // the queue of the context puts later copies to these pages behind this one, but host memory can go at once
    if (wait || std::find(tensors.begin(), tensors.end(), nullptr) != tensors.end()) {
        llama_synchronize(ctx);
    }
    std::lock_guard<std::mutex> lock(c.mutex);
    im->held--;
    c.queued = c.queued || !wait;
    c.reads  = c.reads  || !wait;
    c.changed.notify_all();
    return res;
}

void common_card_image::to_host() const {
    if (im == nullptr) {
        return;
    }
    card & c = get_card();
    std::unique_lock<std::mutex> lock(c.mutex);
    GGML_ASSERT(im->complete || im->n_card == 0);
    im->urgent = true;
    c.changed.notify_all();
    const common_wait::scope scope(common_wait::PAGES);
    c.changed.wait(lock, [&]() { return im->n_card == 0; });
}
