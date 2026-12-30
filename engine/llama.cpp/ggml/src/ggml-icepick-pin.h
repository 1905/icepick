#pragma once

#include "ggml-icepick.h"

#include <stddef.h>

// pin-cap: how long it takes to pin host memory depends on the host. 0.12 ms per MiB on most, 2 to 8 ms in some rented containers (RTX 3090, 28 Dec 2026). The state
// of a chat with 44,600 tokens of Qwen4-35B-A3B has 1.0 to 1.6 GiB, so there the server waited 4 to 16 s whenever another chat came. Memory above this size is only
// pinned if the host does it fast; else it stays normal memory, and the driver copies in pieces through its own.
// Checkpoints are smaller and do not grow with the prompt: 63 to 70 MiB for Qwen4-35B-A3B, 78 and 40 (draft) MiB for Muse Glimmer 30B.
// ICEPICK_OFF=pin-cap: pin any size, as before
static constexpr size_t ICEPICK_PIN_CAP      = 128u*1024*1024;
static constexpr size_t ICEPICK_PIN_PROBE    = 8u*1024*1024;
static constexpr int    ICEPICK_PIN_N_PROBES = 3;
static constexpr float  ICEPICK_SLOW_PIN     = 0.3f; // ms per MiB, above it normal memory is faster

static inline bool icepick_pin_cap_off() {
    static const bool off = icepick_off("pin-cap");
    return off;
}

// probe(i): pins and frees ICEPICK_PIN_PROBE bytes, returns the time in ms, or 0 if it failed: then the caller tries the large one as before.
// One slow probe can be bad luck, another thread may pin memory at the same time. So one fast probe is enough for "fast"
template <typename F>
static bool icepick_pins_slowly(F && probe) {
    for (int i = 0; i < ICEPICK_PIN_N_PROBES; ++i) {
        const float ms = probe(i);
        if (ms*(1024*1024)/ICEPICK_PIN_PROBE <= ICEPICK_SLOW_PIN) {
            return false;
        }
    }
    return true;
}
