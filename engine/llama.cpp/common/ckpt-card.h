#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// What a request has to save stays on the device first. ICEPICK_OFF=ckpt-card: the way of ckpt-memory.h
//
// A context checkpoint (66 MB) and the state of a whole chat (up to 2 GB) need host memory. To pin new host memory takes 8 to 60 ms
// for 66 MB, depending on the host, and normal memory makes the host wait for the device. The device has about 5 GB that nobody
// uses. So the state is copied to pages on the device, which takes 0.1 to 3 ms and no host memory, and a thread moves the oldest
// pages to normal host memory later, page by page, through one small pinned block that is made at the start. It works while the
// server is idle, a request waits for one page at most. The speed of pinning does not matter any more, so nothing is measured.
//
// The memory is made of pieces. If the device has little free memory later, because a kernel or another program took it, the thread
// empties a piece and gives it back while the server is idle.
struct common_card_memory {
    // the rest of the device memory becomes pages. false: switched off, or not enough memory
    static bool start(ggml_backend_dev_t dev);
    static void stop(); // no image may be left on the device
    static bool active();

    static void set_busy(bool busy);
    // the state of the chat has this size: keep so much free for the case that the next request brings another chat
    static void set_state_size(size_t size);

    static bool can_hold(size_t size_a, size_t size_b);
    // the same for a checkpoint: if pages are missing, but the thread can free enough of them, wait for it. That takes a few milliseconds,
    // to bring the state to the host takes 30
    static bool make_room(size_t size_a, size_t size_b);

    // whether these states find free pages whenever a request comes: the thread keeps half of the pages free at most
    static bool always_holds(size_t size_a, size_t size_b);

    // large enough for a page of its own
    static bool is_large(size_t size);

    // a checkpoint has these two states: keep room for the ones of the next request
    static void set_ckpt_size(size_t size_a, size_t size_b);

    // all copies that were queued until now are done: call it after llama_synchronize() of all contexts
    static void complete_all();

    // A context reads pages for a load that nobody waited for. Another context may only write to pages behind that: its queue knows
    // nothing of the first one. Call reads_done() after llama_synchronize() of the context that reads
    static bool reads_queued();
    static void reads_done();

    // The thread frees this memory of common_no_init_allocator: 2 GB take about a quarter of a second. false: do it yourself
    static bool free_later(void * ptr, size_t size);

    // small pinned memory for one row of the draft state, nullptr: none left
    static uint8_t * row_alloc(size_t size);
    static void      row_free(uint8_t * ptr);

    struct stats {
        size_t n_pages  = 0;
        size_t n_free   = 0;
        size_t n_images = 0; // that still have pages on the device
        size_t n_saved  = 0; // states that went to the device
        size_t n_full   = 0; // states that found no room
        size_t n_moved  = 0; // pages that went to the host
        size_t n_given  = 0; // pages that were given back to the device
        size_t n_freed  = 0; // blocks of host memory that the thread freed
        size_t min_free = 0; // the least free memory of the device after a request
    };
    static stats get_stats();
    static void  wait_idle(); // until the thread has nothing to do, for tests

    // host memory that is allocated in this scope is not touched: the state may never come to the host
    struct untouched {
        const bool before;
        explicit untouched(bool on);
        ~untouched();
        static bool on();
    };
};

// One state. The host memory has room for all of it, but as long as pages are on the device only the parts between the tensors are
// valid there. Declare it behind the host memory, so that it goes first.
struct common_card_image {
    common_card_image() = default;
    common_card_image(common_card_image && other) noexcept : im(other.im) { other.im = nullptr; }
    common_card_image & operator=(common_card_image && other) noexcept;
    ~common_card_image() { reset(); }

    // queue the copy of the state to the device. false: no room, nothing happened
    bool save(llama_context * ctx, uint8_t * host, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags);

    // the state goes back to the context, from the device or the host. Returns the size, 0: failed
    // wait: until the copies are done, for a context that is not the one that saves most of the states
    size_t load(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, bool wait) const;

    void to_host() const; // wait until all of it is in host memory. The copies to the device have to be done
    void reset();
    bool on_card() const;

    struct impl;
private:
    impl * im = nullptr;
};
