#pragma once

#include "common.cuh"

// The low 8 bits of (int) roundf(x) for |x| <= 2^22, also for halves (away from zero) and NaN (0).
// A conversion from float to integer runs at 2 per clock and SM on compute capability 12.0, additions at 128:
//   https://docs.nvidia.com/cuda/cuda-programming-guide, table of the throughput of native arithmetic instructions
// Both additions round toward zero, as roundf itself does it: |x| + 0.5, then the integer part moves to the end of the mantissa.
// tools/cuda-5090/mm-check compares it with roundf for all floats.
static __device__ __forceinline__ int8_t ggml_cuda_round_i8(const float x) {
    // a block of zeros gives NaN, which the conversion turns into 0. The minimum of NaN and 2^22 is 2^22, its low bits are 0
    const float a = fminf(fabsf(x), 4194304.0f);
    const int   m = __float_as_int(__fadd_rz(__fadd_rz(a, 0.5f), 8388608.0f));
    const int   s = __float_as_int(x) >> 31;
    return (int8_t) ((m ^ s) - s);
}
