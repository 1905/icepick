#pragma once
// Runs CUDA kernels on the CPU: every thread of a block is a coroutine, warp and block operations wait for all lanes.
// Copies with cp.async happen as late as allowed, when the thread waits for them, and shared memory starts with garbage.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <vector>
#include <sys/mman.h>

#undef __launch_bounds__
#define __launch_bounds__(...)

struct emu_idx { unsigned x, y, z; };
static emu_idx blockIdx, threadIdx, blockDim, gridDim;

static constexpr int EMU_MAX_THREADS = 1024, EMU_STACK = 256*1024;
// swapcontext makes a system call at every switch, this only changes the stack and the registers that a call must keep
asm(".text\n.globl emu_switch\nemu_switch:\n"
    "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\nmovq %rsp, (%rdi)\n"
    "movq (%rsi), %rsp\npopq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
extern "C" void emu_switch(void ** from, void ** to);
static void * emu_main, * emu_ctx[EMU_MAX_THREADS];
static char * emu_stacks = (char *) mmap(nullptr, size_t(EMU_MAX_THREADS)*EMU_STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
static bool emu_done[EMU_MAX_THREADS];
static int  emu_cur, emu_nthreads;
static int  emu_barriers[EMU_MAX_THREADS]; // block barriers passed
static int  emu_warp_ops[EMU_MAX_THREADS]; // warp operations passed

[[noreturn]] static void emu_fail(const char * what) {
    printf("FAILED: %s, block %u %u %u, thread %d\n", what, blockIdx.x, blockIdx.y, blockIdx.z, emu_cur);
    exit(1);
}
static void emu_unknown(const char * op) { printf("unknown instruction %s\n", op); emu_fail("unknown instruction"); }

static void emu_yield() { const int t = emu_cur; emu_switch(&emu_ctx[t], &emu_main); }

static void __syncthreads() {
    const int n = ++emu_barriers[emu_cur];
    for (bool all = false; !all; ) {
        all = true;
        for (int t = 0; t < emu_nthreads; ++t) {
            if (emu_barriers[t] < n) {
                if (emu_done[t]) emu_fail("a thread ended before a barrier of the others");
                all = false;
            }
        }
        if (!all) emu_yield();
    }
}

static int __syncthreads_or(int p) {
    static int any[2]; static int turn[EMU_MAX_THREADS];
    const int t = emu_cur, n = ++turn[t] & 1;
    any[n] |= p != 0;
    __syncthreads();
    const int res = any[n];
    __syncthreads(); // all have read it
    any[n] = 0;
    __syncthreads();
    return res;
}

// every lane hands in v, then all lanes see the values of the warp
template <typename T> static const T * emu_warp(const T & v) {
    static_assert(sizeof(T) <= 64, "too large");
    alignas(16) static char slot[2][EMU_MAX_THREADS][64];
    static T res[2][32];
    const int t = emu_cur, w = t/32*32, n = ++emu_warp_ops[t], p = n & 1;
    memcpy(slot[p][t], &v, sizeof(T));
    for (bool all = false; !all; ) {
        all = true;
        for (int l = w; l < w + 32; ++l) {
            if (emu_warp_ops[l] < n) {
                if (emu_done[l]) emu_fail("a lane ended before a warp operation");
                all = false;
            }
        }
        if (!all) emu_yield();
    }
    for (int l = 0; l < 32; ++l) memcpy((void *) &res[p][l], slot[p][w + l], sizeof(T));
    return res[p];
}

template <typename T> static T __shfl_sync(unsigned, T v, int lane, int = 32) { return emu_warp(v)[lane & 31]; }
template <typename T> static T __shfl_up_sync(unsigned, T v, unsigned d, int = 32) { const int l = emu_cur % 32; return emu_warp(v)[l >= (int) d ? l - d : l]; }
template <typename T> static T __shfl_down_sync(unsigned, T v, unsigned d, int = 32) { const int l = emu_cur % 32; return emu_warp(v)[l + d < 32 ? l + d : l]; }
template <typename T> static T __shfl_xor_sync(unsigned, T v, unsigned x, int = 32) { return emu_warp(v)[(emu_cur % 32) ^ x]; }

static void     __syncwarp(unsigned = ~0u) { emu_warp(0); }
static unsigned __ballot_sync(unsigned, int p) { const int * v = emu_warp(p); unsigned r = 0; for (int l = 0; l < 32; ++l) r |= (unsigned) (v[l] != 0) << l; return r; }
static int      __all_sync(unsigned m, int p) { return __ballot_sync(m, p) == ~0u; }
static int      __any_sync(unsigned m, int p) { return __ballot_sync(m, p) != 0; }
static int      __reduce_add_sync(unsigned, int x) { const int * v = emu_warp(x); int r = 0; for (int l = 0; l < 32; ++l) r += v[l]; return r; }
static int      __popc(unsigned x) { return __builtin_popcount(x); }
static int      __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static int      __dp4a(int a, int b, int c) { for (int i = 0; i < 4; ++i) c += ((int8_t *) &a)[i]*((int8_t *) &b)[i]; return c; }
static unsigned __byte_perm(unsigned x, unsigned y, unsigned s) { const uint64_t v = (uint64_t) y << 32 | x; unsigned r = 0; for (int i = 0; i < 4; ++i) r |= (unsigned) (v >> 8*(s >> 4*i & 7) & 0xFF) << 8*i; return r; }
static unsigned __vsub4(unsigned a, unsigned b) { for (int i = 0; i < 4; ++i) ((uint8_t *) &a)[i] -= ((uint8_t *) &b)[i]; return a; }
static unsigned __vcmpne4(unsigned a, unsigned b) { unsigned r = 0; for (int i = 0; i < 4; ++i) r |= (((uint8_t *) &a)[i] != ((uint8_t *) &b)[i] ? 0xFFu : 0u) << 8*i; return r; }
static unsigned __umulhi(unsigned a, unsigned b) { return (unsigned) (((uint64_t) a*b) >> 32); }
static int      __ffs(unsigned x) { return __builtin_ffs((int) x); }
static int      __clz(unsigned x) { return x ? __builtin_clz(x) : 32; }
static unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned s) { return s ? (lo >> s) | (hi << (32 - s)) : lo; }
static unsigned __float_as_uint(float x) { unsigned u; memcpy(&u, &x, 4); return u; }
static float    __uint_as_float(unsigned u) { float x; memcpy(&x, &u, 4); return x; }
static int      __float2int_rn(float x) { return (int) nearbyintf(x); }
static int      atomicAdd(int * p, int v) { const int old = *p; *p += v; return old; } // threads only change at barriers and warp operations
static int      atomicExch(int * p, int v) { const int old = *p; *p = v; return old; }
static unsigned atomicOr(unsigned * p, unsigned v) { const unsigned old = *p; *p |= v; return old; }
static int      atomicMax(int * p, int v) { const int old = *p; *p = v > old ? v : old; return old; }
static int      atomicMin(int * p, int v) { const int old = *p; *p = v < old ? v : old; return old; }
static int      emu_sms = 1; // blocks take turns on them, their numbers have gaps
static int      emu_smid() { return 3*(blockIdx.x % emu_sms) + 1; }
static size_t   emu_n_prefetch;
static void     emu_prefetch(const void * p) { (void) *(const volatile char *) p; emu_n_prefetch++; } // the address sanitizer sees addresses outside of the matrix
static float    rsqrtf(float x) { return 1.0f/sqrtf(x); }
static void     __trap() { emu_fail("trap"); }

// ---- tensor core, the fragments as in the PTX documentation

struct emu_regs { int a[4]; int b[2]; };

static void emu_mma_s8_k32(int * d, const int * a, const int * b) {
    const emu_regs * r = emu_warp(emu_regs { { a[0], a[1], a[2], a[3] }, { b[0], b[1] } });
    const int g = emu_cur % 32 / 4, t = emu_cur % 4;
    for (int l = 0; l < 4; ++l) {
        const int row = g + 8*(l / 2), col = 2*t + l % 2;
        int sum = 0;
        for (int k4 = 0; k4 < 8; ++k4) {
            const int8_t * x = (const int8_t *) &r[4*(row % 8) + k4 % 4].a[2*(k4 / 4) + row / 8];
            const int8_t * y = (const int8_t *) &r[4*col       + k4 % 4].b[k4 / 4];
            for (int i = 0; i < 4; ++i) sum += x[i]*y[i];
        }
        d[l] += sum;
    }
}

static void emu_mma_s8_k16(int * d, const int * a, const int * b) {
    const emu_regs * r = emu_warp(emu_regs { { a[0], a[1], 0, 0 }, { b[0], 0 } });
    const int g = emu_cur % 32 / 4, t = emu_cur % 4;
    for (int l = 0; l < 4; ++l) {
        const int row = g + 8*(l / 2), col = 2*t + l % 2;
        int sum = 0;
        for (int k4 = 0; k4 < 4; ++k4) {
            const int8_t * x = (const int8_t *) &r[4*(row % 8) + k4].a[row / 8];
            const int8_t * y = (const int8_t *) &r[4*col       + k4].b[0];
            for (int i = 0; i < 4; ++i) sum += x[i]*y[i];
        }
        d[l] += sum;
    }
}

// The order of the sums inside of the hardware is not documented. This model adds in the order of k and rounds each time, so
// it depends on the operands, their order and the start value as the real one does.
static void emu_mma_bf16_k16(float * d, const int * a, const int * b) {
    const emu_regs * r = emu_warp(emu_regs { { a[0], a[1], a[2], a[3] }, { b[0], b[1] } });
    const auto value = [](int x, int half) { const uint32_t u = half ? (uint32_t) x & 0xFFFF0000u : (uint32_t) x << 16; float f; memcpy(&f, &u, 4); return f; };
    const int g = emu_cur % 32 / 4, t = emu_cur % 4;
    for (int l = 0; l < 4; ++l) {
        const int row = g + 8*(l / 2), col = 2*t + l % 2;
        float sum = d[l];
        for (int k2 = 0; k2 < 8; ++k2) {
            const int x = r[4*(row % 8) + k2 % 4].a[2*(k2 / 4) + row / 8];
            const int y = r[4*col       + k2 % 4].b[k2 / 4];
            sum += value(x, 0)*value(y, 0);
            sum += value(x, 1)*value(y, 1);
        }
        d[l] = sum;
    }
}

// half precision products, the sum starts with the old value and is rounded to its type at the end
template <typename F> static void emu_mma_f16(const int * a, const int * b, F && cell) {
    const emu_regs * r = emu_warp(emu_regs { { a[0], a[1], a[2], a[3] }, { b[0], b[1] } });
    const int g = emu_cur % 32 / 4, t = emu_cur % 4;
    for (int l = 0; l < 4; ++l) {
        const int row = g + 8*(l / 2), col = 2*t + l % 2;
        cell(l, [&](float sum) {
            for (int k2 = 0; k2 < 8; ++k2) {
                const half2 x = *(const half2 *) &r[4*(row % 8) + k2 % 4].a[2*(k2 / 4) + row / 8];
                const half2 y = *(const half2 *) &r[4*col       + k2 % 4].b[k2 / 4];
                sum += __half2float(x.x)*__half2float(y.x);
                sum += __half2float(x.y)*__half2float(y.y);
            }
            return sum;
        });
    }
}
static int emu_n_mma; // products of a warp, counted by its first lane
static void emu_mma_f16_k16_f32(int * d, const int * a, const int * b) {
    emu_n_mma += emu_cur % 32 == 0;
    emu_mma_f16(a, b, [&](int l, auto && add) { float v; memcpy(&v, d + l, 4); v = add(v); memcpy(d + l, &v, 4); });
}
static void emu_mma_f16_k16_f16(int * d, const int * a, const int * b) {
    emu_n_mma += emu_cur % 32 == 0;
    emu_mma_f16(a, b, [&](int l, auto && add) { half * v = (half *) d + l; *v = __float2half(add(__half2float(*v))); });
}

template <typename P> static void emu_ldmatrix(int n, bool trans, int * d, const P * p) {
    if ((uintptr_t) p % 16 != 0) emu_fail("ldmatrix from an address that is not a multiple of 16");
    const void * const * rows = emu_warp((const void *) p);
    const int g = emu_cur % 32 / 4, t = emu_cur % 4;
    for (int m = 0; m < n; ++m) {
        if (!trans) {
            d[m] = ((const int *) rows[8*m + g])[t];
        } else {
            const uint16_t lo = ((const uint16_t *) rows[8*m + 2*t])[g], hi = ((const uint16_t *) rows[8*m + 2*t + 1])[g];
            d[m] = (int) (lo | (uint32_t) hi << 16);
        }
    }
}

// ---- shared memory

extern char * emu_shared; // of the kernel that runs
static size_t emu_shared_size;

static unsigned __cvta_generic_to_shared(const void * p) { return (unsigned) ((const char *) p - emu_shared); }

struct emu_copy { unsigned dst; const void * src; };
static std::deque<std::vector<emu_copy>> emu_groups[EMU_MAX_THREADS];
static std::vector<emu_copy>             emu_open  [EMU_MAX_THREADS];

static void emu_cp_async(unsigned dst, const void * src) {
    if (dst % 16 != 0 || (uintptr_t) src % 16 != 0) emu_fail("cp.async with a bad address");
    if (dst + 16 > emu_shared_size)                 emu_fail("cp.async behind the shared memory");
    memset(emu_shared + dst, 0x5C, 16); // the old value is gone, the new one is not there yet
    emu_open[emu_cur].push_back({ dst, src });
}
static void emu_cp_async_commit() { emu_groups[emu_cur].push_back(std::move(emu_open[emu_cur])); emu_open[emu_cur].clear(); }
static void emu_cp_async_wait(int n) {
    auto & groups = emu_groups[emu_cur];
    if (n == 0 && !emu_open[emu_cur].empty()) emu_cp_async_commit();
    for (; (int) groups.size() > n; groups.pop_front()) for (const emu_copy & c : groups.front()) memcpy(emu_shared + c.dst, c.src, 16);
}

// ---- launch

static std::function<void()> emu_body;
static void emu_entry() { emu_body(); emu_done[emu_cur] = true; emu_yield(); abort(); }

// blocks run one after the other in random order, the threads of a block in random order too
static void emu_launch(emu_idx grid, emu_idx block, size_t nbytes_shared, std::function<void()> f) {
    static std::mt19937 rng(7);
    emu_body = std::move(f); gridDim = grid; blockDim = block;
    emu_nthreads = block.x*block.y; emu_shared_size = nbytes_shared;
    std::vector<emu_idx> blocks;
    for (unsigned z = 0; z < grid.z; ++z) for (unsigned y = 0; y < grid.y; ++y) for (unsigned x = 0; x < grid.x; ++x) blocks.push_back({ x, y, z });
    std::shuffle(blocks.begin(), blocks.end(), rng);
    std::vector<int> order(emu_nthreads);
    for (int t = 0; t < emu_nthreads; ++t) order[t] = t;
    for (const emu_idx & b : blocks) {
        blockIdx = b;
        memset(emu_shared, 0x77, nbytes_shared);
        std::shuffle(order.begin(), order.end(), rng);
        int left = emu_nthreads;
        for (int t = 0; t < emu_nthreads; ++t) {
            emu_done[t] = false; emu_barriers[t] = emu_warp_ops[t] = 0; emu_groups[t].clear(); emu_open[t].clear();
            void ** sp = (void **) (emu_stacks + size_t(t + 1)*EMU_STACK) - 2; // ret leaves the stack as a call would
            *sp = (void *) emu_entry;
            for (int r = 0; r < 6; ++r) *--sp = nullptr;
            emu_ctx[t] = sp;
        }
        while (left > 0) {
            for (int t : order) {
                if (!emu_done[t]) {
                    emu_cur = t; threadIdx = { t % block.x, t / block.x, 0 };
                    emu_switch(&emu_main, &emu_ctx[t]);
                    left -= emu_done[t];
                }
            }
        }
    }
}

template <typename A, typename B> static auto min(A a, B b) { using C = std::common_type_t<A, B>; return (C) a < (C) b ? (C) a : (C) b; }
template <typename A, typename B> static auto max(A a, B b) { using C = std::common_type_t<A, B>; return (C) a > (C) b ? (C) a : (C) b; }

// from here on the headers of the project see a Blackwell GPU
#define __CUDA_ARCH__ 1200
