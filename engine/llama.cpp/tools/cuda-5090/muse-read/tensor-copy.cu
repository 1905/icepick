// dbg: what a tensor copy of 80 x N bytes puts into shared memory, for different swizzles and box widths
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <vector>
struct alignas(64) M { uint64_t v[16]; };
__global__ void k(const __grid_constant__ M m, const int x, const int y, const int bytes, uint8_t * out) {
    extern __shared__ __align__(128) char s[]; uint64_t * b = (uint64_t *) (s + 65536); const unsigned bs = (unsigned) __cvta_generic_to_shared(b), d = (unsigned) __cvta_generic_to_shared(s);
    for (int i = threadIdx.x; i < 65536; i += 256) s[i] = 0;
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bs) : "memory");
    __syncthreads();
    if (threadIdx.x == 0) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bs), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" :: "r"(d), "l"(&m), "r"(x), "r"(y), "r"(bs) : "memory"); }
    int ok = 0; for (int n = 0; n < 200000 && !ok; ++n) asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(bs) : "memory");
    __syncthreads(); for (int i = threadIdx.x; i < 65536; i += 256) out[i] = s[i]; if (threadIdx.x == 0) out[65536] = ok;
}
int main() {
    typedef CUresult (*enc_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *, const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    enc_t enc = (enc_t) dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuTensorMapEncodeTiled"); const int P = 3744, R = 512; std::vector<uint8_t> h(P*R); for (size_t i = 0; i < h.size(); ++i) h[i] = (i*2654435761u) >> 24;
    uint8_t * g, * o; cudaMalloc(&g, h.size()); cudaMemcpy(g, h.data(), h.size(), cudaMemcpyHostToDevice); cudaMalloc(&o, 65537); cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536 + 64);
    struct { int w, sw; const char * n; } t[] = { { 80, 0, "80 none" }, { 64, 0, "64 none" }, { 48, 0, "48 none" }, { 16, 0, "16 none" }, { 80, 3, "80 swizzle 128" }, { 128, 3, "128 swizzle 128" }, { 128, 0, "128 none" } };
    for (auto & c : t) for (int rows : { 128, 256 }) { M m; const cuuint64_t dim[2] = { P, R }, str[1] = { P }; const cuuint32_t box[2] = { (cuuint32_t) c.w, (cuuint32_t) rows }, one[2] = { 1, 1 }; const CUtensorMapSwizzle sw = c.sw ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE;
        const CUresult e = enc((CUtensorMap *) &m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, g, dim, str, box, one, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); if (e) { printf("%-16s x %3d: map error %d\n", c.n, rows, (int) e); continue; }
        const int x = 5*72 - 8, y = 128; k<<<1, 256, 65536 + 64>>>(m, x, y, c.w*rows, o); cudaError_t q = cudaGetLastError(); if (!q) q = cudaDeviceSynchronize(); if (q) { printf("%-16s x %3d: %s\n", c.n, rows, cudaGetErrorString(q)); return 1; }
        std::vector<uint8_t> r(65537); cudaMemcpy(r.data(), o, 65537, cudaMemcpyDeviceToHost);
        for (int pitch : { c.w, 128, 64, 96 }) { int bad = 0; for (int i = 0; i < rows; ++i) for (int b = 0; b < c.w; ++b) { const int bb = c.sw ? b ^ ((i & 7) << 4) : b; const size_t at = (size_t) i*pitch + bb; if (at >= 65536 || r[at] != h[(size_t) (y + i)*P + x + b]) ++bad; } printf("%-16s x %3d, pitch %3d: %6d of %6d bytes wrong, arrived %d\n", c.n, rows, pitch, bad, rows*c.w, r[65536]); }
        size_t last = 0; for (size_t i = 0; i < 65536; ++i) if (r[i]) last = i; printf("      last byte that is not 0: %zu\n", last); }
}
