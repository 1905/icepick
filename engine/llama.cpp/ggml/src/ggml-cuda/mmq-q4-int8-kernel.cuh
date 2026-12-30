#pragma once
// Prompt blocks times Q4_K or NVFP4 weights: weights and columns as int8 with one scale per 128 values of k, the tensor cores add up 128 products by themselves.
// - The order of k inside of a stage is free as long as both sides agree. Here lane t of a group of 4 lanes always has block t of 32 values (of the 4 blocks of a stage),
//   so it needs the scale and the offset of this one block only.
// - Q4_K: w = a*q - m becomes the high byte of q*f + o in 16 bits, two weights per multiplication.
//   NVFP4: a table of the 8 sizes that a code can have, as int8, for each scale (16 values), and the codes are the selector of a byte permutation.
// - Each warp has 16 rows and all columns of a tile: a weight is unpacked once per tile. It copies its own rows, nobody waits for that. The columns of a stage are one bulk copy.
//   Loads and answers of barriers and atomics take long, so all of them are asked for some products before they are needed.
// - As many SMs as there are tiles of columns (a team) work on the same rows at the same time: their weights come from video memory once.
// - The work is cut along k between the teams. A team writes the sums of the tile that it does not end FIRST and ends the tile of the team before it LAST: no second job.
// PTX: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (mma, cp.async, cp.async.bulk, mbarrier)
#include "common.cuh"
#include "common-launch.cuh"

#include <cstdint>

static constexpr int   Q4I_K    = 128;         // values of k per stage
static constexpr int   Q4I_I    = 128;         // rows of a tile. With a gate: 64 of the gate and the same 64 of up, 8 and 8 in turn
static constexpr int   Q4I_NW   = 8;           // warps, 16 rows each
static constexpr int   Q4I_NSEG = 4;
static constexpr int   Q4I_KO   = 1;           // the work is cut at multiples of so many stages
static constexpr float Q4I_BIAS = 12582912.0f; // 1.5*2^23: an integer sum that starts here is already a float. |sum| <= 128*127*127 < 2^22
static constexpr int   Q4I_SW   = 16*80;       // bytes of a stage of weights of a warp: 16 heads of 16 bytes, 16 x 64 bytes
static constexpr int   Q4I_NSW  = 2;

static constexpr __host__ __device__ int q4i_nbytes_y(const int J) { return J*(Q4I_K + 4); }        // codes and scales of a stage
static constexpr __host__ __device__ int q4i_nstages_y(const int J) { return J <= 128 ? 3 : 2; }
static constexpr __host__ __device__ int q4i_nbytes_shared(const int J) { return q4i_nstages_y(J)*q4i_nbytes_y(J) + Q4I_NW*Q4I_NSW*Q4I_SW + 64; }
static_assert(q4i_nbytes_shared(256) <= 99*1024 && q4i_nbytes_shared(128) <= 99*1024, "too much shared memory");

// place of the scale of column c of a tile: the 16 bytes of a lane are 2 columns of 2 neighbouring tiles of 8
static __host__ __device__ __forceinline__ int q4i_scale_idx(const int c) { return ((c/16)*4 + (c%8)/2)*4 + ((c/8)%2)*2 + c%2; }

struct q4i_params {
    const char * w[Q4I_NSEG];    // Q4_K or NVFP4 rows
    const char * w_gate;        // not nullptr: one matrix, dst = silu(w_gate x)*(w[0] x)
    const float * scale[Q4I_NSEG]; // NVFP4: of the whole matrix, or nullptr
    float      * dst[Q4I_NSEG];
    int          stride[Q4I_NSEG]; // of the columns of dst
    int          end[Q4I_NSEG];  // first tile of rows behind this matrix, unused places too
    const char * y;             // [tile of columns][stage][q4i_nbytes_y]
    float      * part;          // [block][Q4I_NW][J/8][32][4]
    int        * flag;          // [block][Q4I_NW], quantize_q4_int8 clears them
    int64_t row_bytes;
    int nstages, ntj, ncols, nteams;
};

static __device__ __forceinline__ unsigned q4i_sh(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
#if __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ void q4i_wait(uint64_t * b, const unsigned parity) {
    unsigned ok;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(q4i_sh(b)), "r"(parity) : "memory");
    } while (!ok);
}
// whether the phase is complete, without waiting. The answer takes long, so it is asked for before it is needed
static __device__ __forceinline__ int q4i_test(uint64_t * b, const unsigned parity) {
    int ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(q4i_sh(b)), "r"(parity) : "memory");
    return ok;
}
#endif // __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ int   q4i_int  (const float x) { return (int) __float_as_uint(x); }
static __device__ __forceinline__ float q4i_float(const int   x) { return __uint_as_float((unsigned) x); }
static __device__ __forceinline__ float q4i_rcp(const float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

// 4 codes of NVFP4, the low halves of the bytes of v, by the table of the sizes 0 to 7. A selector with the high bit gives 8 copies of the high bit of the byte, here 0:
// so the positive codes minus the negative ones. PTX: prmt
static __device__ __forceinline__ unsigned q4i_prmt(const unsigned lo, const unsigned hi, const unsigned sel) { unsigned r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel)); return r; }
static __device__ __forceinline__ int q4i_codes(const unsigned v, const unsigned (&table)[2]) {
    const unsigned x = v & 0x0F0F0F0Fu, sel = __byte_perm(x | (x >> 4), 0, 0x4420);
    return (int) ((q4i_prmt(table[0], table[1], sel) + 0x80808080u - q4i_prmt(table[0], table[1], sel ^ 0x8888u)) ^ 0x80808080u);
}
// half a scale of NVFP4, for the codes times 2: exponent and mantissa of a float that is 2^119 times too small. Without .ftz, the codes 1 to 7 are subnormal in both formats
static __device__ __forceinline__ float q4i_ue4m3(const unsigned c) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(__uint_as_float(c << 20)), "f"(6.6461399789245794e35f)); return r; }

template <bool first> static __device__ __forceinline__ void q4i_mma(int (&c)[4], const int (&a)[4], const int b0, const int b1, const int bias) {
    if constexpr (first) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(bias));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// the work of a team in the order in which it is done: the beginning of a tile that another team ends, whole tiles, the rest of a tile that another team began
struct q4i_order {
    int s0, n, tail, ntail, nmid, mid;
    static __device__ __forceinline__ int first(const q4i_params & p, const int team) { return int(team*(int64_t(p.end[Q4I_NSEG - 1])*p.nstages/Q4I_KO)/p.nteams)*Q4I_KO; }
    __device__ __forceinline__ void set(const q4i_params & p, const int team) {
        s0 = first(p, team);
        const int s1 = first(p, team + 1), ns = p.nstages;
        n  = s1 - s0;
        const int head_end = s0 % ns ? min(s1, (s0/ns + 1)*ns) : s0;
        tail  = (s1/ns)*ns;
        ntail = s1 % ns && tail >= head_end ? s1 - tail : 0;
        mid   = head_end;
        nmid  = s1 - ntail - head_end;
    }
    int tile0[3], stage0;
    unsigned inv; // 2^32/nstages, rounded up
    __device__ __forceinline__ void prepare(const q4i_params & p) {
        tile0[0] = tail/p.nstages; tile0[1] = mid/p.nstages; tile0[2] = s0/p.nstages; stage0 = s0 % p.nstages;
        inv = 0xFFFFFFFFu/(unsigned) p.nstages + 1;
    }
    // tile of rows and stage of the i-th stage of the work, without a division
    __device__ __forceinline__ void find(const int i, const int ns, int & tile, int & stage) const {
        const bool in_tail = i < ntail, in_mid = i < ntail + nmid;
        const int  j = in_tail ? i : in_mid ? i - ntail : i - ntail - nmid + stage0;
        const int  q = (int) __umulhi((unsigned) j, inv);
        tile  = (in_tail ? tile0[0] : in_mid ? tile0[1] : tile0[2]) + q;
        stage = j - q*ns;
    }
};

struct q4i_rows { int A[4][4]; float z[2], mz[2]; }; // 16 rows, 4 products along k. scale of the rows g and g + 8, and -BIAS times it

// FLOW 0: a warp unpacks the next stage behind the products of this one. 1: in the middle of them, the two warps of a quarter of the SM half a stage apart
// NV: NVFP4 weights, else Q4_K
template <int J, int FLOW, bool NV>
__launch_bounds__(Q4I_NW*32, 1)
static __global__ void mul_mat_q4_int8(const q4i_params p) {
#if __CUDA_ARCH__ >= 1200
    extern __shared__ __align__(16) char smem[];
    constexpr int NJ = J/8, JG = 2, NG = NJ/JG, NSY = q4i_nstages_y(J), SY = q4i_nbytes_y(J);
    char     * sw   = smem + NSY*SY + (threadIdx.x/32)*Q4I_NSW*Q4I_SW; // of this warp
    uint64_t * full = (uint64_t *) (smem + NSY*SY + Q4I_NW*Q4I_NSW*Q4I_SW);
    int      * done = (int *) (full + NSY);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    const int team = blockIdx.x / p.ntj, jt = blockIdx.x % p.ntj, ns = p.nstages;
    const bool glu = p.w_gate != nullptr;
    const int bias = q4i_int(Q4I_BIAS);
    q4i_order at;
    at.set(p, team);
    at.prepare(p);

    if (threadIdx.x == 0) {
        for (int s = 0; s < NSY; ++s) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(q4i_sh(full + s)) : "memory"); done[s] = 0; }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); // before another thread or the copy unit uses them
    }
    __syncthreads();
    ggml_cuda_pdl_sync();
    if (at.n <= 0) { return; }

    const auto load_y = [&](const int i) { // one thread: the columns of the i-th stage
        int tile, stage;
        at.find(i, ns, tile, stage);
        const int st = i % NSY;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(q4i_sh(full + st)), "r"(SY) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(q4i_sh(smem + st*SY)), "l"(p.y + (int64_t(jt)*ns + stage)*SY), "r"(SY), "r"(q4i_sh(full + st)) : "memory");
    };
    const auto find = [&](const int it, int & row) { // matrix and first row of a tile of rows
        int m = 0, begin = 0;
#pragma unroll
        for (int k = 0; k < Q4I_NSEG - 1; ++k) { if (it >= p.end[k]) { m = k + 1; begin = p.end[k]; } }
        row = (it - begin)*(glu ? Q4I_I/2 : Q4I_I);
        return m;
    };
    const auto load_w = [&](const int i) { // a warp: its rows of the i-th stage
        if (i < at.n) {
            int row, tile, stage;
            at.find(i, ns, tile, stage);
            const int m = find(tile, row);
            row += glu ? warp*8 : warp*16;
            const unsigned d = q4i_sh(sw + (i % Q4I_NSW)*Q4I_SW);
            const int64_t off = NV ? int64_t(stage)*72 - (stage%2)*8 : int64_t(stage/2)*144; // NVFP4: 80 bytes from the 16 byte boundary before the two blocks
#pragma unroll
            for (int l = 0; l < 3; ++l) { // 16 rows x (head and 4 pieces)
                const int piece = l*32 + lane, r = piece/5, k = piece%5;
                if (piece < 80) {
                    const char * x = glu ? (r < 8 ? p.w_gate : p.w[0]) + int64_t(row + r%8)*p.row_bytes : p.w[m] + int64_t(row + r)*p.row_bytes;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(NV ? d + r*80 + k*16 : k == 0 ? d + r*16 : d + 256 + r*64 + (k - 1)*16), "l"(x + off + (NV ? k*16 : k == 0 ? 0 : 16 + (stage%2)*64 + (k - 1)*16)) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // the i-th stage of the weights into registers, and the copy of the one that takes its place
    const auto unpack = [&](q4i_rows & to, const int i) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        const char * s = sw + (i % Q4I_NSW)*Q4I_SW;
        int tile, stage;
        at.find(i, ns, tile, stage);
        const int h = stage % 2, s8 = 8*t;
        const unsigned mask = t & 1 ? 0x00F000F0u : 0x000F000Fu;
        const float    unit = t & 1 ? 1.0f/16.0f : 1.0f, unit7 = t & 1 ? -7.5f*16.0f : -7.5f;
        if constexpr (NV) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const char * x = s + (g + 8*r)*80 + h*8 + (t/2)*36; // the block of this lane
                const unsigned sc = *(const unsigned *) x >> 16*(t%2) & 0x7F7Fu, s0 = sc & 0xFF, s1 = sc >> 8;
                unsigned top = max(s0, s1);
                top = max(top, __shfl_xor_sync(0xffffffffu, top, 1));
                top = max(top, __shfl_xor_sync(0xffffffffu, top, 2));
                const float z = q4i_ue4m3(top), iz = top ? (127.0f*256.0f/12.0f)*q4i_rcp(z) : 0.0f; // the largest value that a code can have, 12 times this half scale, becomes 127
                to.z [r] = z*(12.0f/127.0f);
                to.mz[r] = z*(-Q4I_BIAS*12.0f/127.0f);
                unsigned v[4]; // the order is chosen so that the lanes of a warp read different banks
#pragma unroll
                for (int e = 0; e < 4; ++e) { v[e] = ((const unsigned *) (x + 4 + (t%2)*16))[e ^ (t%2 ? 2 : 0)]; }
#pragma unroll
                for (int q = 0; q < 2; ++q) { // 16 values: the first 8 are the low halves of 8 bytes
                    const unsigned f = (unsigned) q4i_int(fmaf(q4i_ue4m3(q ? s1 : s0), iz, Q4I_BIAS)) & 0xFFFFu; // 256 times the size of the value 0.5
                    const unsigned a = f*0x00020000u + 0x00800080u, b = f*0x00030001u + 0x00800080u, c = f*0x00080004u + 0x00800080u, d = f*0x000C0006u + 0x00800080u;
                    const unsigned table[2] = { __byte_perm(a, b, 0x7351), __byte_perm(c, d, 0x7351) };
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const unsigned w = t%2 ? v[(2*q + e) ^ 2] : v[2*q + e];
                        to.A[2*q    ][2*e + r] = q4i_codes(w,      table);
                        to.A[2*q + 1][2*e + r] = q4i_codes(w >> 4, table);
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4  hd = *(const uint4 *) (s + (g + 8*r)*16);
                const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&hd.x));
                const unsigned lo = hd.w >> s8, ys = hd.y >> s8, zs = hd.z >> s8;
                const unsigned ls = h ? (lo & 15)        | ((ys >> 2) & 0x30) : ys & 63;
                const unsigned lm = h ? ((lo >> 4) & 15) | ((zs >> 2) & 0x30) : zs & 63;
                const float a = dm.x*(float) ls, m = dm.y*(float) lm;
                float z = fmaxf(m, fabsf(fmaf(15.0f, a, -m)));
                z = fmaxf(z, __shfl_xor_sync(0xffffffffu, z, 1));
                z = fmaxf(z, __shfl_xor_sync(0xffffffffu, z, 2));
                const float iz = z > 0.0f ? (127.0f*256.0f)*q4i_rcp(z) : 0.0f, ax = a*iz;
                const float fa = fmaf(ax, unit, Q4I_BIAS);                                          // factor, for the high halves of the bytes a 16th
                const float fo = fmaf(-m, iz, fmaf(fa - Q4I_BIAS, unit7, fmaf(ax, 7.5f, Q4I_BIAS + 128.0f))); // offset, half a unit for rounding, and the rounding of the factor taken out in the middle
                const unsigned f = __float_as_uint(fa) & 0xFFFFu, o = __byte_perm(__float_as_uint(fo), 0, 0x1010);
                to.z [r] = z*(1.0f/127.0f);
                to.mz[r] = z*(-Q4I_BIAS/127.0f);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const uint4 q = *(const uint4 *) (s + 256 + (g + 8*r)*64 + (t/2)*32 + k*16);
                    const unsigned v[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        to.A[2*k + e/2][2*(e%2) + r] = (int) __byte_perm((v[e] & mask)*f + o, ((v[e] >> 8) & mask)*f + o, 0x7351);
                    }
                }
            }
        }
        __syncwarp(); // all lanes have read this place
        load_w(i + Q4I_NSW);
    };

    if (threadIdx.x == 0) { for (int i = 0; i < NSY && i < at.n; ++i) { load_y(i); } }
    for (int i = 0; i < Q4I_NSW; ++i) { load_w(i); }
    float sum[NJ][4] = {{0.0f}};
    q4i_rows now, next;
    unpack(next, 0);
    int here = 0, before = 0;
    int   B[JG][4][2];
    float dB[2][JG][2];
    // a piece of 16 bytes has a word of each of the 4 lanes of a group. The pieces of 8 columns lie in 8 different places of the 128 bytes, else the banks of shared memory collide
    const auto codes = [&](const int i, const int j0, const int k) {
#pragma unroll
        for (int jj = 0; jj < JG; ++jj) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];" : "=r"(B[jj][2*k][0]), "=r"(B[jj][2*k][1]), "=r"(B[jj][2*k + 1][0]), "=r"(B[jj][2*k + 1][1])
                : "r"(q4i_sh(smem + (i % NSY)*SY + ((j0 + jj)*8 + lane%8)*Q4I_K + ((4*k + lane/8) ^ (lane%8))*16)));
        }
    };
    const auto scales = [&](const int i, const int j0, const int b) {
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(dB[b][0][0]), "=f"(dB[b][0][1]), "=f"(dB[b][1][0]), "=f"(dB[b][1][1])
            : "r"(q4i_sh(smem + (i % NSY)*SY + J*Q4I_K + (j0/2*4 + t)*16)));
    };
    q4i_wait(full, 0);
    codes(0, 0, 0); codes(0, 0, 1); scales(0, 0, 0);

#pragma unroll 1
    for (int i = 0; i < at.n; ++i) {
        now = next;
        const int st = i % NSY;
        // the i-th stage is there: the group before has asked
        if (lane == 0 && before == Q4I_NW - 1) { // this warp was the last one that has read the columns before: the next copy into their place
            const int old = i - 1;
            done[old % NSY] = 0;
            if (old + NSY < at.n) { load_y(old + NSY); }
        }

#pragma unroll
        for (int n = 0; n < NG; ++n) {
            const int  b    = n % 2;
            const bool last = n + 1 == NG;
            if (n == NG/2 && i + 1 < at.n) { here = q4i_test(full + (i + 1) % NSY, ((i + 1) / NSY) & 1); } // the answer takes long
            if (FLOW && ((n == 0 && warp < Q4I_NW/2) || (n == NG/2 && warp >= Q4I_NW/2))) { unpack(next, i + 1); }
            if (last && i + 1 < at.n && !here) { q4i_wait(full + (i + 1) % NSY, ((i + 1) / NSY) & 1); }
            int S[JG][4];
#pragma unroll
            for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
                for (int k = 2*k2; k < 2*k2 + 2; ++k) {
#pragma unroll
                    for (int jj = 0; jj < JG; ++jj) {
                        if (k == 0) { q4i_mma<true>(S[jj], now.A[k], B[jj][k][0], B[jj][k][1], bias); } else { q4i_mma<false>(S[jj], now.A[k], B[jj][k][0], B[jj][k][1], bias); }
                    }
                }
                // the columns of the next group take the registers that are free now
                if (!last) {
                    codes(i, (n + 1)*JG, k2);
                    if (k2 == 0) { scales(i, (n + 1)*JG, b ^ 1); }
                } else if (i + 1 < at.n) {
                    codes(i + 1, 0, k2);
                    if (k2 == 0) { scales(i + 1, 0, b ^ 1); }
                }
                __syncwarp(); // the compiler may not move the loads over it. Without it each load ends up right before its product
            }
#pragma unroll
            for (int jj = 0; jj < JG; ++jj) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    sum[n*JG + jj][l] = fmaf(fmaf(q4i_float(S[jj][l]), now.z[l/2], now.mz[l/2]), dB[b][jj][l%2], sum[n*JG + jj][l]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) { before = atomicAdd(done + st, 1); } // the result is used after the next weights are unpacked
        if (!FLOW) { unpack(next, i + 1); }

        int tile, stage;
        at.find(i, ns, tile, stage);
        const bool tile_ends = stage + 1 == ns;
        if (tile_ends || i + 1 == at.n || i + 1 == at.ntail) {
            const auto part = [&](const int q) { return p.part + ((int64_t(q)*p.ntj + jt)*Q4I_NW + warp)*(NJ*32*4) + 4*lane; };
            const auto flag = [&](const int q) { return p.flag + (q*p.ntj + jt)*Q4I_NW + warp; };
            if (!tile_ends) { // another team ends this tile
                float * o = part(team);
#pragma unroll
                for (int j = 0; j < NJ; ++j) { *(float4 *) (o + j*128) = make_float4(sum[j][0], sum[j][1], sum[j][2], sum[j][3]); }
                __threadfence();
                __syncwarp();
                if (lane == 0) { *(volatile int *) flag(team) = 1; }
            } else {
                if (i >= at.ntail + at.nmid) { // others began it: their sums. They wrote them at their beginning
                    for (int q = team - 1; ; --q) {
                        if (lane == 0) { while (*(volatile int *) flag(q) == 0) { } }
                        __syncwarp();
                        __threadfence();
                        const float * o = part(q);
#pragma unroll
                        for (int j = 0; j < NJ; ++j) {
                            float4 v;
                            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(o + j*128) : "memory");
                            sum[j][0] += v.x; sum[j][1] += v.y; sum[j][2] += v.z; sum[j][3] += v.w;
                        }
                        if (q4i_order::first(p, q) <= tile*ns) { break; }
                    }
                }
                int row;
                const int m = find(tile, row);
                row += (glu ? warp*8 : warp*16) + g;
                const float whole = NV && p.scale[m] ? *p.scale[m] : 1.0f;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int col = jt*J + j*8 + 2*t + l;
                        if (col < p.ncols) {
                            float * o = p.dst[m] + int64_t(col)*p.stride[m] + row;
                            if (glu) {
                                o[0] = sum[j][l]/(1.0f + expf(-sum[j][l]))*sum[j][l + 2];
                            } else {
                                o[0] = NV ? sum[j][l]*whole : sum[j][l];
                                o[8] = NV ? sum[j][l + 2]*whole : sum[j][l + 2];
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) { sum[j][l] = 0.0f; }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { // to initialise a valid barrier again is undefined, and the next block may get the same memory
        for (int s = 0; s < NSY; ++s) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(q4i_sh(full + s)) : "memory"); }
    }
#else
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 1200
}

// the columns as int8 with a scale per 128 values
static constexpr int Q4I_QSTAGES = 4; // per block
template <int J>
__launch_bounds__(256, 1)
static __global__ void quantize_q4_int8(const float * x, const int stride, char * y, const int nstages, const int ncols, int * flag, const int nflags) {
#if __CUDA_ARCH__ >= 1200
    ggml_cuda_pdl_sync();
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        for (int i = threadIdx.x; i < nflags; i += 256) { flag[i] = 0; }
    }
    const int lane = threadIdx.x % 32, col = blockIdx.x*8 + threadIdx.x/32, jt = col/J, c = col % J;
#pragma unroll
    for (int q = 0; q < Q4I_QSTAGES; ++q) {
        const int stage = blockIdx.y*Q4I_QSTAGES + q;
        if (stage >= nstages) { break; }
        const float4 v = col < ncols ? *(const float4 *) (x + int64_t(col)*stride + stage*Q4I_K + 4*lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int s = 16; s > 0; s /= 2) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s)); }
        const float id = m > 0.0f ? 127.0f*q4i_rcp(m) : 0.0f;
        const unsigned w = __byte_perm(__byte_perm(q4i_int(fmaf(v.x, id, Q4I_BIAS)), q4i_int(fmaf(v.y, id, Q4I_BIAS)), 0x0040), __byte_perm(q4i_int(fmaf(v.z, id, Q4I_BIAS)), q4i_int(fmaf(v.w, id, Q4I_BIAS)), 0x0040), 0x5410);
        char * o = y + (int64_t(jt)*nstages + stage)*q4i_nbytes_y(J);
        *(unsigned *) (o + c*Q4I_K + ((lane%8) ^ (c & 7))*16 + (lane/8)*4) = w;
        if (lane == 0) { ((float *) (o + J*Q4I_K))[q4i_scale_idx(c)] = m*(1.0f/127.0f); }
    }
#else
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= 1200
}
