// rates: how many results a clock and an SM of the card gives for the instructions that our kernels wait for, about 3 seconds.
// Each kernel runs one block with 16 warps on every SM. The instructions are independent, so the unit is the limit and not a latency.
// It answers: do FP16 and BF16 products with FP32 sums run at half speed on this card, is F2I really 2 per clock, how fast is L2.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("FAILED %s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

static constexpr int N_ITER = 4096;
enum op { INT8_32, FP16_FP32, BF16_FP32, FP16_FP16, FFMA, I2F, F2I, FRND, FADD_ROUND, DP4A, N_OPS };
static const char * const names[N_OPS] = { "INT8 16x8x32", "FP16 16x8x16, FP32 sums", "BF16 16x8x16, FP32 sums", "FP16 16x8x16, FP16 sums", "fused multiply-add",
    "integer to float", "float to integer", "round to integer value", "round with two additions", "dp4a" };
// results of an instruction of a warp: products for tensor instructions, values for the others
static const double results[N_OPS] = { 4096, 2048, 2048, 2048, 32, 32, 32, 32, 32, 128 };
static const char * const units[N_OPS] = { "products", "products", "products", "products", "values", "values", "values", "values", "values", "products" };

template <int OP> __launch_bounds__(512, 1) static __global__ void loop(const int n, const int seed, int * out, long long * clk) {
    int   a[4], b[2], c[8][4];
    float f[8];
    for (int i = 0; i < 4; ++i) { a[i] = seed; }
    b[0] = b[1] = seed;
    for (int k = 0; k < 8; ++k) { f[k] = (float) (seed + k); for (int i = 0; i < 4; ++i) { c[k][i] = seed; } }
    const long long t0 = clock64();
#pragma unroll 1
    for (int it = 0; it < n; ++it) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int (&d)[4] = c[k];
            if constexpr (OP == INT8_32) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (OP == FP16_FP32) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (OP == BF16_FP32) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (OP == FP16_FP16) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (OP == FFMA) {
                asm volatile("fma.rn.f32 %0, %0, %1, %1;" : "+f"(f[k]) : "f"(f[(k + 1) % 8]));
            } else if constexpr (OP == I2F) {
                asm volatile("cvt.rn.f32.s32 %0, %1;" : "=f"(f[k]) : "r"(d[0]));
            } else if constexpr (OP == F2I) {
                asm volatile("cvt.rzi.s32.f32 %0, %1;" : "=r"(d[0]) : "f"(f[k]));
            } else if constexpr (OP == FRND) {
                asm volatile("cvt.rzi.f32.f32 %0, %0;" : "+f"(f[k]));
            } else if constexpr (OP == FADD_ROUND) {
                asm volatile("add.rz.f32 %0, %0, %1;\n\tadd.rz.f32 %0, %0, %2;" : "+f"(f[k]) : "f"(0.5f), "f"(8388608.0f));
            } else {
                asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(d[0]) : "r"(a[0]), "r"(b[0]));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) { clk[blockIdx.x] = clock64() - t0; }
    int s = 0;
    for (int k = 0; k < 8; ++k) { s ^= __float_as_int(f[k]); for (int i = 0; i < 4; ++i) { s ^= c[k][i]; } }
    if (s == 0x12345678 + seed) { out[blockIdx.x] = s; }
}

// 16 bytes per thread and step from a buffer that all SMs read again and again
__launch_bounds__(512, 1) static __global__ void read_all(const int4 * p, const size_t n, const int passes, int * out) {
    const size_t threads = (size_t) gridDim.x*512;
    const size_t t = (size_t) blockIdx.x*512 + threadIdx.y*32 + threadIdx.x;
    int s = 0;
#pragma unroll 1
    for (int r = 0; r < passes; ++r) {
        for (size_t i = (t + (size_t) r*7919*512) % threads; i + 3*threads < n; i += 4*threads) {
            const int4 a = p[i], b = p[i + threads], c = p[i + 2*threads], d = p[i + 3*threads];
            s += a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.x ^ c.y ^ d.z;
        }
    }
    if (s == 0x12345678) { out[blockIdx.x] = s; }
}

template <int OP> static int run(const int nsm, int * out, long long * clk) {
    loop<OP><<<nsm, dim3(32, 16)>>>(N_ITER, 0, out, clk);
    CHECK(cudaDeviceSynchronize());
    double best = 1e30;
    std::vector<long long> c(nsm);
    for (int r = 0; r < 3; ++r) {
        loop<OP><<<nsm, dim3(32, 16)>>>(N_ITER, 0, out, clk);
        CHECK(cudaMemcpy(c.data(), clk, nsm*sizeof(long long), cudaMemcpyDeviceToHost));
        std::sort(c.begin(), c.end());
        best = std::min(best, (double) c[nsm/2]);
    }
    printf("rate %-26s %7.1f %s per clock and SM\n", names[OP], results[OP]*16*8*N_ITER/best, units[OP]);
    return 0;
}

int main() {
    int nsm = 0;
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    nsm = prop.multiProcessorCount;
    printf("rate card %s, %d SMs, compute capability %d.%d\n", prop.name, nsm, prop.major, prop.minor);
    int * out = nullptr; long long * clk = nullptr;
    CHECK(cudaMalloc(&out, 4096)); CHECK(cudaMalloc(&clk, 8192));
    int bad = run<INT8_32>(nsm, out, clk) | run<FP16_FP32>(nsm, out, clk) | run<BF16_FP32>(nsm, out, clk) | run<FP16_FP16>(nsm, out, clk) | run<FFMA>(nsm, out, clk) | run<I2F>(nsm, out, clk) |
        run<F2I>(nsm, out, clk) | run<FRND>(nsm, out, clk) | run<FADD_ROUND>(nsm, out, clk) | run<DP4A>(nsm, out, clk);
    for (const size_t mb : { 16, 48, 80, 2048 }) {
        int4 * p = nullptr;
        CHECK(cudaMalloc(&p, mb << 20)); CHECK(cudaMemset(p, 1, mb << 20));
        const int passes = mb > 1000 ? 1 : 32;
        double best = 1e30;
        for (int r = 0; r < 4; ++r) {
            cudaEvent_t a, b; float ms = 0;
            CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b)); CHECK(cudaEventRecord(a));
            read_all<<<nsm, dim3(32, 16)>>>(p, (mb << 20)/16, passes, out);
            CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b)); CHECK(cudaEventElapsedTime(&ms, a, b));
            best = std::min(best, (double) ms); cudaEventDestroy(a); cudaEventDestroy(b);
        }
        printf("rate read %4zu MB again and again   %7.0f GB/s\n", mb, passes*(double) (mb << 20)/best*1e-6);
        CHECK(cudaFree(p));
    }
    return bad;
}
