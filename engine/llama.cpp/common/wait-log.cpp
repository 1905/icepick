#include "wait-log.h"

#include "ggml.h"
#include "../src/llama-ext.h"

#include <atomic>

static thread_local common_wait::times   t_thread;
static thread_local common_wait::scope * t_scope = nullptr;
static std::atomic<int64_t>              t_pin_all { 0 };

common_wait::times common_wait::get() {
    times res = t_thread;
    res.pin_all = t_pin_all;
    return res;
}

int64_t common_wait::scope::device_us() const {
    int64_t res = 0;
    for (llama_context * c : ctx) {
        res += c ? llama_get_wait_times(c, false).device : 0;
    }
    return res;
}

common_wait::scope::scope(phase p, llama_context * ctx_a, llama_context * ctx_b) :
        p(p), ctx { ctx_a, ctx_b }, t_device(device_us()), outer(t_scope), t_start(ggml_time_us()), t_pin(t_start) {
    if (outer != nullptr) {
        outer->stop(t_start);
    }
    t_scope = this;
}

common_wait::scope::~scope() {
    const int64_t t_us = ggml_time_us();
    stop(t_us);
    t_thread.device += device_us() - t_device;
    if (p == PIN) {
        t_pin_all += t_us - t_pin;
    }
    if (outer != nullptr) {
        outer->t_start = t_us;
    }
    t_scope = outer;
}

void common_wait::scope::stop(int64_t t_us) {
    t_thread.us[p] += t_us - t_start;
}
