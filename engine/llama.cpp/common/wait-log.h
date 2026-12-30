#pragma once

#include <cstdint>

struct llama_context;

// Where the time goes until the first word of a request. The server compares the times of its thread before and after, and writes
// one line if a request waited much longer than its reading explains. See server_context_impl::log_slow_first_word()
struct common_wait {
    enum phase {
        SAVE,  // a checkpoint or the state of a chat goes away
        LOAD,  // it comes back
        PAGES, // the thread of ckpt-card has a page that is needed
        PIN,   // new pinned memory
        FREE,  // large host memory is given back
        N_PHASES,
    };

    struct times {
        int64_t us[N_PHASES] = {}; // of this thread
        int64_t device       = 0;  // so much of it waited for the device, llama_wait_times has it too
        int64_t pin_all      = 0;  // of all threads: a pin holds up the jobs of the others
    };
    static times get();

    // the time in this scope belongs to the phase, without the scopes inside it. The contexts: those that can wait for the device in it
    struct scope {
        explicit scope(phase p, llama_context * ctx_a = nullptr, llama_context * ctx_b = nullptr);
        ~scope();
        scope(const scope &) = delete;
        scope & operator=(const scope &) = delete;

    private:
        void stop(int64_t t_us);

        int64_t device_us() const;

        const phase     p;
        llama_context * ctx[2];
        int64_t         t_device;
        scope *     outer;
        int64_t     t_start;
        int64_t     t_pin;
    };
};
