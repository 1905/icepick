// ggml_cuda_round_i8 and roundf for all floats up to 2^22, the infinities and all NaN.
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <atomic>
#include <vector>
#define __device__
#define __forceinline__ inline
static int   __float_as_int(float x) { int i; memcpy(&i, &x, 4); return i; }
// the threads below round toward zero
static float __fadd_rz(float a, float b) { volatile float r = a + b; return r; }
// PTX min: if one operand is NaN, the result is the other one. fminf of C makes an exception for signaling NaN
static float emu_fminf(float a, float b) { return a != a ? b : b != b ? a : a < b ? a : b; }
#define fminf emu_fminf
#include "round-fast-only.cuh"

int main() {
    std::atomic<long> bad { 0 }, n { 0 };
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 8; ++t) threads.emplace_back([&, t]() {
        fesetround(FE_TOWARDZERO);
        long b = 0, c = 0;
        for (uint64_t u = t; u < (1ull << 32); u += 8) {
            const uint32_t v = (uint32_t) u; float x; memcpy(&x, &v, 4);
            const bool nan = (v & 0x7FFFFFFF) > 0x7F800000;
            if (!nan && !((v & 0x7FFFFFFF) <= 0x4A800000)) continue; // up to 2^22
            // what the card does today: |x| + 0.5 rounded toward zero, cut to an integer, NaN becomes 0. C roundf does the same
            const int want = nan ? 0 : (int) roundf(x);
            if (ggml_cuda_round_i8(x) != (int8_t) want && b++ == 0) printf("%.9g (%08x): %d, not %d\n", x, v, ggml_cuda_round_i8(x), (int8_t) want);
            c++;
        }
        bad += b; n += c;
    });
    for (auto & t : threads) t.join();
    printf("%ld floats: %s\n", (long) n, bad ? "DIFFERENT" : "same bits");
    return bad != 0;
}
