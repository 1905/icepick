#pragma once

#include "ggml.h"

#include <string.h>

// GGML_OP_ARGMAX with a defined result on ties: the mode is op param 0. Only the CPU and the CUDA backend know it.
enum ggml_argmax_mode {
    GGML_ARGMAX_ANY    = 0, // ggml_argmax()
    GGML_ARGMAX_UNIQUE = 1, // -1 if the maximum occurs more than once or the row has a NaN
    GGML_ARGMAX_FIRST  = 2, // the lowest index of the maximum, NaNs are skipped, 0 if there is nothing else
    GGML_ARGMAX_TOP    = 3, // see ggml_top_ext()
};

static inline struct ggml_tensor * ggml_argmax_ext(struct ggml_context * ctx, struct ggml_tensor * a, enum ggml_argmax_mode mode) {
    struct ggml_tensor * result = ggml_argmax(ctx, a);

    const int32_t param = (int32_t) mode;
    memcpy(&result->op_params[0], &param, sizeof(param));

    return result;
}

// The n highest values of each row, highest first, equal ones by index: I32 [2*n, rows], n indices and then the n values as float.
// The first index is -1 if there is no result: the row has a NaN or fewer than n values, or too many values are as high (CUDA only).
static inline struct ggml_tensor * ggml_top_ext(struct ggml_context * ctx, struct ggml_tensor * a, int32_t n) {
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2*n, a->ne[1]);

    result->op     = GGML_OP_ARGMAX;
    result->src[0] = a;

    const int32_t params[2] = { (int32_t) GGML_ARGMAX_TOP, n };
    memcpy(result->op_params, params, sizeof(params));

    return result;
}
