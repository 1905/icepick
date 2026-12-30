#pragma once

#include "ggml.h"

#include <stdint.h>

// Host times of one request, to see where the time until its first word goes. Off unless ICEPICK_STAMPS is set:
//   1: only the times
//   2: also waits for the device behind every batch, so that its own time shows (the request gets slower)
// The server starts a list when a request arrives and prints it as one line of JSON on stderr when the answer is complete.
#ifdef __cplusplus
extern "C" {
#endif

GGML_API int icepick_stamps_mode;

// name: a string constant. a, b: any numbers, b can be a pointer (printed as a small number, in the order of their first use)
GGML_API void icepick_stamp_add  (const char * name, int64_t a, const void * b);
GGML_API void icepick_stamp_begin(int64_t t_us); // time zero, drops the list
GGML_API void icepick_stamp_print(int64_t id);

#ifdef __cplusplus
}
#endif

#define ICEPICK_STAMP(name, a, b) \
    do { \
        if (icepick_stamps_mode) { \
            icepick_stamp_add(name, (int64_t) (a), (const void *) (b)); \
        } \
    } while (0)
