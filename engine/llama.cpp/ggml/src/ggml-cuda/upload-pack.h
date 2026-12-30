#pragma once

// Several small uploads in one job: the words of all of them lie in one array, a list says where they go.
// Plain C++, so that a test can run the loop of the kernels on the CPU.

#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define GGML_UPLOAD_PACK_FN __host__ __device__ __forceinline__
#else
#define GGML_UPLOAD_PACK_FN inline
#endif

#define GGML_UPLOAD_PACK_MAX_ITEMS 32

// parameters of up to 4096 bytes work with every driver, more needs R530
// ref: https://developer.nvidia.com/blog/cuda-12-1-supports-large-kernel-parameters/
#define GGML_UPLOAD_PACK_INLINE_WORDS 832

struct ggml_upload_pack_item {
    uint32_t * dst;
    uint32_t   begin; // first word in the array
    uint32_t   n;     // words, 0 behind the last item
};

struct ggml_upload_pack_list {
    ggml_upload_pack_item items[GGML_UPLOAD_PACK_MAX_ITEMS];
    uint32_t n_words;
    uint32_t n_items;
};

struct ggml_upload_pack_inline {
    ggml_upload_pack_list list;
    uint32_t words[GGML_UPLOAD_PACK_INLINE_WORDS];
};

static_assert(sizeof(ggml_upload_pack_inline) <= 4096, "too large for the parameters of a kernel");

// the words first, first + stride, ... of the array: every word once if each first < stride runs
GGML_UPLOAD_PACK_FN void ggml_upload_pack_copy(const ggml_upload_pack_list & list, const uint32_t * words, uint32_t first, uint32_t stride) {
    uint32_t i = 0;
    for (uint32_t w = first; w < list.n_words; w += stride) {
        while (w - list.items[i].begin >= list.items[i].n) {
            i++;
        }
        list.items[i].dst[w - list.items[i].begin] = words[w];
    }
}
