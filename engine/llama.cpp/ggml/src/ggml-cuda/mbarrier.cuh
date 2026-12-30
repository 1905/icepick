#pragma once

// Barriers in shared memory that count arrivals (mbarrier) and copies that report to them, for kernels in which some warps only load and the others only
// compute. Compute capability 9.0 or higher.
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (9.7.10.28 cp.async, 9.7.15.16 mbarrier)

#include <cuda_runtime.h>
#include <cstdint>

static __device__ __forceinline__ unsigned exh_sh(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __device__ __forceinline__ void exh_init(uint64_t * b, const unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(exh_sh(b)), "r"(n) : "memory");
}
static __device__ __forceinline__ void exh_wait(uint64_t * b, const unsigned parity) {
    unsigned ok;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(exh_sh(b)), "r"(parity) : "memory");
    } while (!ok);
}
static __device__ __forceinline__ void exh_arrive(uint64_t * b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(exh_sh(b)) : "memory"); }
// arrives when all copies that this thread asked for are there
static __device__ __forceinline__ void exh_copies_arrive(uint64_t * b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(exh_sh(b)) : "memory"); }
static __device__ __forceinline__ void exh_copy16(void * d, const void * s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(exh_sh(d)), "l"(s) : "memory"); }
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
