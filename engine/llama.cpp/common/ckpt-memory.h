#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// Memory of the context checkpoints. A checkpoint of a recurrent model has a fixed size, 66 MB for Qwen4-35B-A3B, and each
// request makes two or three. To touch and pin that much fresh memory takes longer than the copy from the GPU, and the GPU
// waits meanwhile. So blocks of pinned memory are kept and used again, and a thread prepares the next ones between the requests.
// On a host that pins memory slowly it only does so in a longer pause, and a checkpoint without a block uses normal memory.
struct common_ckpt_memory {
    static void * allocate  (size_t size);
    static void   deallocate(void * ptr, size_t size);

    // host memory of the device that the checkpoints are copied from, nullptr: stop the thread and use normal memory
    static void set_buffer_type(ggml_backend_buffer_type_t buft);

    // true while a request runs: the thread makes no new blocks. To pin memory holds a lock of the driver, and the next jobs of
    // the GPU would wait for it
    static void set_busy(bool busy);

    struct stats {
        size_t n_ready  = 0; // requests that got a block that was there
        size_t n_new    = 0; // requests that had to wait for a new one
        size_t n_normal = 0; // requests that got normal memory, because this host pins memory slowly
        size_t n_kept   = 0; // blocks that nobody uses at the moment
    };
    static stats get_stats();

    static void wait_prepared(); // until the thread has nothing to do, for tests
};

template <typename T>
struct common_ckpt_allocator : std::allocator<T> {
    template <typename U> struct rebind { using other = common_ckpt_allocator<U>; };

    common_ckpt_allocator() = default;
    template <typename U> common_ckpt_allocator(const common_ckpt_allocator<U> &) {}

    // leave the elements uninitialized, callers fill them
    template <typename U> void construct(U * p) { ::new ((void *) p) U; }
    template <typename U, typename... Args> void construct(U * p, Args &&... args) { ::new ((void *) p) U(std::forward<Args>(args)...); }

    T *  allocate  (size_t n)        { return (T *) common_ckpt_memory::allocate(n*sizeof(T)); }
    void deallocate(T * p, size_t n) { common_ckpt_memory::deallocate(p, n*sizeof(T)); }
};

using common_ckpt_data = std::vector<uint8_t, common_ckpt_allocator<uint8_t>>;

// Memory for the state of a whole chat, which the prompt cache keeps while another chat runs: 774 MB for 25,000 tokens of
// Qwen4-35B-A3B. To pin fresh memory of that size takes 94 ms, the copy from the GPU 18 ms. So a thread pins it ahead, while the
// server is idle. Memory that comes back is used for the next state.
struct common_state_memory {
    static void * allocate  (size_t size);
    static void   deallocate(void * ptr, size_t size);

    // whether the device can write to this memory without the host. false: normal memory
    static bool is_pinned(const void * ptr);

    // host memory of the device, nullptr: stop the thread and use normal memory
    static void set_buffer_type(ggml_backend_buffer_type_t buft);

    // The server is idle, and the next states have about these sizes. The thread starts after a second: to pin memory holds a lock
    // of the driver, and an agent often sends the next request at once. Empty: a request runs
    static void prepare(const std::vector<size_t> & sizes);

    // The server is idle, and the next states have another place (ckpt-card): the thread gives the memory back, also after a second
    static void release();
};

template <typename T>
struct common_state_allocator : common_ckpt_allocator<T> {
    template <typename U> struct rebind { using other = common_state_allocator<U>; };

    common_state_allocator() = default;
    template <typename U> common_state_allocator(const common_state_allocator<U> &) {}

    T *  allocate  (size_t n)        { return (T *) common_state_memory::allocate(n*sizeof(T)); }
    void deallocate(T * p, size_t n) { common_state_memory::deallocate(p, n*sizeof(T)); }
};

// sequence state data, filled by llama_state_seq_get_data_ext()
using common_state_data = std::vector<uint8_t, common_state_allocator<uint8_t>>;
