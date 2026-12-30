#pragma once

#include <cstring>
#include <initializer_list>

// whether the kernels that were written for the RTX 5090 also run on this card, see ggml/src/ggml-cuda/icepick-cards.cuh: Ampere (compute capability 8.6) and Ada (8.9)
static inline bool icepick_test_ampere_ada(const char * description) {
    if (strstr(description, "Quadro") != nullptr) { // Quadro RTX 4000 is a Turing card
        return false;
    }
    for (const char * name : { "RTX 30", "RTX 40", "RTX A", "Ada", "A10", "A40", "L4" }) {
        if (strstr(description, name) != nullptr) {
            return true;
        }
    }
    return false;
}
