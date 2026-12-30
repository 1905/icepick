#pragma once
#ifndef L8_OFFSETS
#define L8_OFFSETS l8_mma_o16
#endif
// Prompt blocks times Q4_K weights, the weights exact and the columns as int8 with a scale per 32 values, as in mul_mat_q.
// - A block of 32 weights is w = d*ls*q - dmin*lm with 6 bit integers ls and lm. C = sum of q*y is an integer below 2^16, so ls*C + the bits of 12582912.0f, one integer
//   multiply-add, IS the float 12582912 + ls*C. Then one fma with the scale of the columns. 12582912 times these scales is the start value of the sum, and d comes once per 64 values.
// - The offsets are a product of their own: -dmin*lm times (scale*sum of the 32 values of a column), FP16 with FP32 sums, 16 blocks (4 stages) at once.
// - The columns of a stage are one bulk copy, 16 bytes per lane lie next to each other. 32 rows and half of the columns of a tile per warp.
// - Two warps per quarter of the SM cannot hide a wait. So everything that is not a product is spread between the products: the next columns, also over the end of a stage, the next
//   64 weights, the next scales, and the results of the atomics (who starts the next copy) are asked for one group of products before they are used.
// - As many SMs as there are tiles of columns (a team) work on the same rows at the same time: their weights come from video memory once.
// - The work is cut along k between the teams. A team writes the sums of the tile that it does not end FIRST and ends the tile of the team before it LAST: no second job.
// PTX: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (mma, cp.async, cp.async.bulk, mbarrier)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

static constexpr int   L8_K    = 128;         // values of k per stage
static constexpr int   L8_I    = 128;         // rows of a tile. With a gate: 64 of the gate and the same 64 of up, 8 and 8 in turn
static constexpr int   L8_NW   = 8;           // warps, 16 rows each
static constexpr int   L8_NSEG = 4;
static constexpr float L8_BIAS = 12582912.0f; // 1.5*2^23: an integer sum that starts here is already a float. |sum| <= 128*127*127 < 2^22
static constexpr int   L8_SW   = 32*144;      // bytes of 256 values of the weights of a pair of warps: 32 heads of 16 bytes, 32 x 128 bytes
static constexpr int   L8_NSW  = 2;           // such places in shared memory
static constexpr int   L8_KO   = 4;           // stages of an offset product, the work is cut at multiples of it

static constexpr __host__ __device__ int l8_nbytes_y(const int J) { return J*(L8_K + 16 + 8); }  // of a stage: codes, scales, start values
static constexpr __host__ __device__ int l8_nbytes_o(const int J) { return J*2*4*L8_KO; }          // of L8_KO stages: the sums for the offsets, FP16
static constexpr __host__ __device__ int l8_nstages_y(const int J) { return J <= 128 ? 3 : 2; }
static constexpr __host__ __device__ int l8_nbytes_shared(const int J) { return l8_nstages_y(J)*l8_nbytes_y(J) + l8_nbytes_o(J) + L8_NW/2*L8_NSW*L8_SW + 144; }
static_assert(l8_nbytes_shared(128) <= 99*1024, "too much shared memory");

// place of the scale of column c of a tile: the 16 bytes of a lane are 2 columns of 2 neighbouring tiles of 8
static __host__ __device__ __forceinline__ int l8_scale_idx(const int c) { return ((c/16)*4 + (c%8)/2)*4 + ((c/8)%2)*2 + c%2; }

struct l8_params {
    const char * w[L8_NSEG];    // Q4_K rows
    const char * w_gate;        // not nullptr: one matrix, dst = silu(w_gate x)*(w[0] x)
    float      * dst[L8_NSEG];
    int          stride[L8_NSEG]; // of the columns of dst
    int          end[L8_NSEG];  // first tile of rows behind this matrix, unused places too
    const char * y;             // [tile of columns][stage][l8_nbytes_y]
    const char * o;             // [tile of columns][L8_KO stages][l8_nbytes_o]
    float      * part;          // [block][L8_NW][J/8][32][4]
    int        * flag;          // [block][L8_NW], all 0 between two jobs
    int64_t row_bytes;
    int nstages, ntj, ncols, nteams;
};

static __device__ __forceinline__ unsigned l8_sh(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
static __device__ __forceinline__ void l8_wait(uint64_t * b, const unsigned parity) {
    unsigned ok;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(l8_sh(b)), "r"(parity) : "memory");
    } while (!ok);
}
// whether the phase is complete, without waiting. The answer takes long, so it is asked for before it is needed
static __device__ __forceinline__ int l8_test(uint64_t * b, const unsigned parity) {
    int ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(l8_sh(b)), "r"(parity) : "memory");
    return ok;
}
static __device__ __forceinline__ int   l8_int  (const float x) { return (int) __float_as_uint(x); }
static __device__ __forceinline__ float l8_float(const int   x) { return __uint_as_float((unsigned) x); }
static __device__ __forceinline__ float l8_rcp(const float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

template <bool first> static __device__ __forceinline__ void l8_mma(int (&c)[4], const int (&a)[4], const int b0, const int b1, const int bias) {
    if constexpr (first) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(bias));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// the work of a team in the order in which it is done: the beginning of a tile that another team ends, whole tiles, the rest of a tile that another team began
struct l8_order {
    int s0, n, tail, ntail, nmid;
    static __device__ __forceinline__ int first(const l8_params & p, const int team) { return int(team*(int64_t(p.end[L8_NSEG - 1])*p.nstages/L8_KO)/p.nteams)*L8_KO; }
    __device__ __forceinline__ void set(const l8_params & p, const int team) {
        s0 = first(p, team);
        const int s1 = first(p, team + 1), ns = p.nstages;
        n  = s1 - s0;
        const int head_end = s0 % ns ? min(s1, (s0/ns + 1)*ns) : s0;
        tail  = (s1/ns)*ns;
        ntail = s1 % ns && tail >= head_end ? s1 - tail : 0;
        mid   = head_end;
        nmid  = s1 - ntail - head_end;
    }
    int mid;
    int tile0[3], stage0;
    unsigned inv; // 2^32/nstages, rounded up
    __device__ __forceinline__ void prepare(const l8_params & p) {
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


// D += A*B with FP16 factors and FP32 sums
static __device__ __forceinline__ void l8_mma_o(float (&c)[4], const unsigned a0, const unsigned a1, const unsigned a2, const unsigned a3, const unsigned b0, const unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


// 4 values of each lane, one per column, become 4 neighbouring rows of one column: lane bits 2 and 3 are the lowest bits of the row
static __device__ __forceinline__ void l8_turn(float (&v)[4], const int m) {
#pragma unroll
    for (int x = 2; x > 0; x /= 2) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if ((a & x) == 0) {
                const bool  hi  = (m & x) != 0;
                const float got = __shfl_xor_sync(0xffffffffu, hi ? v[a] : v[a | x], 4*x);
                if (hi) { v[a] = got; } else { v[a | x] = got; }
            }
        }
    }
}

struct l8_head { unsigned ls[2][2][2], om[2][2]; float d[2][2]; }; // of 256 values of 32 rows: integer scales of the 8 blocks as bytes, the two offsets of this lane (FP16), d

// the same with FP16 sums over the 16 products: twice as fast on GeForce cards
static __device__ __forceinline__ void l8_mma_o16(float (&c)[4], const unsigned a0, const unsigned a1, const unsigned a2, const unsigned a3, const unsigned b0, const unsigned b1) {
    unsigned d0, d1;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %8};"
        : "=r"(d0), "=r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    const float2 u = __half22float2(*reinterpret_cast<const half2 *>(&d0)), v = __half22float2(*reinterpret_cast<const half2 *>(&d1));
    c[0] += u.x; c[1] += u.y; c[2] += v.x; c[3] += v.y;
}

template <int J>
__launch_bounds__(L8_NW*32, 1)
static __global__ void mul_mat_x7(const l8_params p) {
    extern __shared__ __align__(16) char smem[];
    constexpr int NTX = 2, NJ = J/NTX/8, JG = 2, NG = NJ/JG, NSY = l8_nstages_y(J), SY = l8_nbytes_y(J), SO = l8_nbytes_o(J);
    static_assert(NG >= 4 && NG % 2 == 0, "not enough groups to spread the work");
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4, pair = warp / 2, j_warp = (warp % 2)*NJ*8;
    char     * so     = smem + NSY*SY, * sw = so + SO + pair*L8_NSW*L8_SW;
    uint64_t * full   = (uint64_t *) (so + SO + L8_NW/2*L8_NSW*L8_SW), * full_w = full + NSY + pair*L8_NSW;
    int      * done   = (int *) (full + NSY + L8_NW/2*L8_NSW), * done_w = done + NSY + pair*L8_NSW;
    const int team = blockIdx.x / p.ntj, jt = blockIdx.x % p.ntj, ns = p.nstages;
    const bool glu = p.w_gate != nullptr;
    const int bias = l8_int(L8_BIAS);
    l8_order at;
    at.set(p, team);
    at.prepare(p);

    if (threadIdx.x == 0) {
        for (int s = 0; s < NSY; ++s)            { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"  :: "r"(l8_sh(full + s))       : "memory"); done[s] = 0; }
        for (int s = 0; s < L8_NW/2*L8_NSW; ++s) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(l8_sh(full + NSY + s)) : "memory"); done[NSY + s] = 0; }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); // before another thread or the copy unit uses them
    }
    __syncthreads();
    if (at.n <= 0) { return; }

    const auto bulk = [&](void * d, const void * s, const int n, uint64_t * b) {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(l8_sh(d)), "l"(s), "r"(n), "r"(l8_sh(b)) : "memory");
    };
    const auto load_y = [&](const int i, const int st) { // one thread: the columns of the i-th stage, and the sums for the offsets with the last stage of L8_KO
        int tile, stage;
        at.find(i, ns, tile, stage);
        const bool o = i % L8_KO == L8_KO - 1;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(l8_sh(full + st)), "r"(o ? SY + SO : SY) : "memory");
        bulk(smem + st*SY, p.y + (int64_t(jt)*ns + stage)*SY, SY, full + st);
        if (o) { bulk(so, p.o + (int64_t(jt)*(ns/L8_KO) + stage/L8_KO)*SO, SO, full + st); }
    };
    const auto matrix = [&](const int it, int & row) { // matrix and first row of a tile of rows
        int m = 0, begin = 0;
#pragma unroll
        for (int k = 0; k < L8_NSEG - 1; ++k) { if (it >= p.end[k]) { m = k + 1; begin = p.end[k]; } }
        row = (it - begin)*(glu ? L8_I/2 : L8_I);
        return m;
    };
    const auto load_w = [&](const int b) { // one warp of the pair: 256 values of the 32 rows, the stages 2b and 2b + 1
        int tile, stage, row;
        at.find(2*b, ns, tile, stage);
        const int m = matrix(tile, row);
        row += glu ? pair*16 + (lane/16)*8 + lane%8 : pair*32 + lane;
        const char * x = (glu && (lane/8) % 2 == 0 ? p.w_gate : p.w[m]) + int64_t(row)*p.row_bytes + int64_t(stage/2)*144;
        const unsigned d = l8_sh(sw + (b % L8_NSW)*L8_SW);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + lane*16), "l"(x) : "memory");
#pragma unroll
        for (int k = 0; k < 8; ++k) { // 4 neighbouring rows have the same 32 bytes at 4 places of a line of 128, else the banks collide
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512 + lane*128 + ((k/2) ^ (lane & 3))*32 + (k%2)*16), "l"(x + 16 + k*16) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(l8_sh(full_w + b % L8_NSW)) : "memory");
    };
    const auto read_head = [&](l8_head & to, const char * s) {
#pragma unroll
        for (int x = 0; x < NTX; ++x) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4  hd = *(const uint4 *) (s + (16*x + 8*r + g)*16);
                const float2 dm = __half22float2(*reinterpret_cast<const half2 *>(&hd.x));
                const unsigned l0 = (hd.z >> (8*t)) & 63, l1 = ((hd.w >> (8*t + 4)) & 15) | ((hd.z >> (8*t + 2)) & 0x30);
                const half2 om = __floats2half2_rn(dm.y*-16.0f*(float) l0, dm.y*-16.0f*(float) l1);
                to.ls[x][r][0] = hd.y & 0x3F3F3F3Fu;
                to.ls[x][r][1] = (hd.w & 0x0F0F0F0Fu) | ((hd.y >> 2) & 0x30303030u);
                to.om[x][r]    = *reinterpret_cast<const unsigned *>(&om);
                to.d [x][r]    = dm.x;
            }
        }
    };
    const auto read_codes = [&](uint2 (&to)[NTX][2], const char * s, const int c4) { // 64 values: the low halves of the bytes are block 2*c4, the high ones block 2*c4 + 1
#pragma unroll
        for (int x = 0; x < NTX; ++x) {
#pragma unroll
            for (int r = 0; r < 2; ++r) { to[x][r] = *(const uint2 *) (s + 512 + (16*x + 8*r + g)*128 + (c4 ^ (g & 3))*32 + t*8); }
        }
    };
    int   B[2][JG][2][2];
    float yd[2][JG][2][2], y0[2][JG][2];
    const auto columns = [&](const char * y, const int c, const int j0, const int s) {
#pragma unroll
        for (int jj = 0; jj < JG; ++jj) {
            const int    col = j_warp + (j0 + jj)*8;
            const uint4  v = *(const uint4  *) (y + (col + g)*L8_K + (c ^ (g & 1))*64 + t*16); // neighbouring columns in different halves, else the banks collide
            const float4 z = *(const float4 *) (y + J*L8_K + (c*2*J + (col/2 + t)*4)*4);
            B [s][jj][0][0] = v.x; B [s][jj][0][1] = v.y; B [s][jj][1][0] = v.z; B [s][jj][1][1] = v.w;
            yd[s][jj][0][0] = z.x; yd[s][jj][1][0] = z.y; yd[s][jj][0][1] = z.z; yd[s][jj][1][1] = z.w;
        }
        const float4 v = *(const float4 *) (y + J*(L8_K + 16) + (c*J + ((j_warp/8 + j0)/2*4 + t)*4)*4);
        y0[s][0][0] = v.x; y0[s][0][1] = v.y; y0[s][1][0] = v.z; y0[s][1][1] = v.w;
    };

    if (threadIdx.x == 0) { for (int i = 0; i < NSY && i < at.n; ++i) { load_y(i, i); } }
    if (warp % 2 == 0) { for (int b = 0; b < L8_NSW && 2*b < at.n; ++b) { load_w(b); } }
    float sum[NTX][NJ][4] = {{{0.0f}}};
    unsigned off[2][NTX][2] = {{{0}}};
    l8_head now, next;
    uint2   codes[NTX][2];
    l8_wait(full_w, 0);
    read_head(next, sw);
    read_codes(codes, sw, 0);
    l8_wait(full, 0);
    columns(smem, 0, 0, 0);
    int st = 0, use = 0, before_y = 0, before_w = 0, here_y = 0, here_w = 0;

#pragma unroll 1
    for (int i = 0; i < at.n; ++i) {
        const int  h = i & 1, b = i >> 1, st1 = st + 1 == NSY ? 0 : st + 1, use1 = st1 == 0 ? use ^ 1 : use;
        const bool more = i + 1 < at.n;
        const char * y = smem + st*SY, * w0 = sw + (b % L8_NSW)*L8_SW, * w1 = sw + ((b + 1) % L8_NSW)*L8_SW;
        if (h == 0) {
            now = next;
#pragma unroll
            for (int x = 0; x < NTX; ++x) {
#pragma unroll
                for (int r = 0; r < 2; ++r) { if (b & 1) { off[1][x][r] = next.om[x][r]; } else { off[0][x][r] = next.om[x][r]; } }
            }
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int A[NTX][2][4], f[NTX][2][2];
#pragma unroll
            for (int x = 0; x < NTX; ++x) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned e[2] = { codes[x][r].x, codes[x][r].y }, ls = h ? now.ls[x][r][1] : now.ls[x][r][0];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        A[x][0][2*k + r] = (int) ( e[k]       & 0x0F0F0F0Fu);
                        A[x][1][2*k + r] = (int) ((e[k] >> 4) & 0x0F0F0F0Fu);
                        f[x][r][k]       = (int) ((ls >> (8*(2*c + k))) & 63u);
                    }
                }
            }
            const bool last_codes = h && c == 1; // everything of these 256 values is in registers
            if (last_codes) {
                __syncwarp();
                if (lane == 0) { before_w = atomicAdd(done_w + b % L8_NSW, 1); }
            }
#pragma unroll
            for (int n = 0; n < NG; ++n) {
                const int s = n % 2;
                // what the next groups need. It arrives during the products of this one
                if (n + 1 < NG) {
                    columns(y, c, (n + 1)*JG, s ^ 1);
                } else if (c == 0) {
                    columns(y, 1, 0, s ^ 1);
                } else if (more) {
                    if (!here_y) { l8_wait(full + st1, use1); }
                    columns(smem + st1*SY, 0, 0, s ^ 1);
                }
                if (n == NG - 2 && c == 1 && more) { here_y = l8_test(full + st1, use1); }
                if (n == 1 && last_codes && more)  { here_w = l8_test(full_w + (b + 1) % L8_NSW, ((b + 1)/L8_NSW) & 1); }
                if (n == 1) {
                    if (c == 0 && i > 0 && lane == 0 && before_y == L8_NW - 1) { // this warp was the last one that has read the stage before: the next copy into its place
                        const int free = st == 0 ? NSY - 1 : st - 1;
                        done[free] = 0;
                        if (i - 1 + NSY < at.n) { load_y(i - 1 + NSY, free); }
                    }
                    if (last_codes && __shfl_sync(0xffffffffu, before_w, 0) == 1) { // the second warp of the pair
                        if (lane == 0) { done_w[b % L8_NSW] = 0; }
                        __syncwarp();
                        if (2*(b + L8_NSW) < at.n) { load_w(b + L8_NSW); }
                    }
                }
                if (n == 2) {
                    if (c == 0) {
                        read_codes(codes, w0, 2*h + 1);
                    } else if (h == 0) {
                        read_codes(codes, w0, 2);
                    } else if (more) {
                        if (!here_w) { l8_wait(full_w + (b + 1) % L8_NSW, ((b + 1)/L8_NSW) & 1); }
                        read_head(next, w1);
                        read_codes(codes, w1, 0);
                    }
                }
                int C[2][NTX][JG][4];
#pragma unroll
                for (int k = 0; k < 2; ++k)
#pragma unroll
                    for (int jj = 0; jj < JG; ++jj)
#pragma unroll
                        for (int x = 0; x < NTX; ++x) { l8_mma<true>(C[k][x][jj], A[x][k], B[s][jj][k][0], B[s][jj][k][1], 0); }
#pragma unroll
                for (int x = 0; x < NTX; ++x)
#pragma unroll
                    for (int jj = 0; jj < JG; ++jj)
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            float acc = y0[s][jj][l%2];
                            acc = fmaf(l8_float(C[0][x][jj][l]*f[x][l/2][0] + bias), yd[s][jj][0][l%2], acc);
                            acc = fmaf(l8_float(C[1][x][jj][l]*f[x][l/2][1] + bias), yd[s][jj][1][l%2], acc);
                            sum[x][n*JG + jj][l] = fmaf(acc, now.d[x][l/2], sum[x][n*JG + jj][l]);
                        }
            }
        }
        if (i % L8_KO == L8_KO - 1) { // the offsets of 4 stages
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint2 v = *(const uint2 *) (so + (j_warp + j*8 + g)*(8*L8_KO) + t*8);
#pragma unroll
                for (int x = 0; x < NTX; ++x) { L8_OFFSETS(sum[x][j], off[0][x][0], off[0][x][1], off[1][x][0], off[1][x][1], v.x, v.y); }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // these reads come before the next bulk copy
        __syncwarp();
        if (lane == 0) { before_y = atomicAdd(done + st, 1); }

        int tile, stage;
        at.find(i, ns, tile, stage);
        const bool tile_ends = stage + 1 == ns;
        if (tile_ends || !more || i + 1 == at.ntail) {
            const auto part = [&](const int k) { return p.part + ((int64_t(k)*p.ntj + jt)*L8_NW + warp)*(NTX*NJ*32*4) + 4*lane; };
            const auto flag = [&](const int k) { return p.flag + (k*p.ntj + jt)*L8_NW + warp; };
            if (!tile_ends) { // another team ends this tile
                float * o = part(team);
#pragma unroll
                for (int j = 0; j < NTX*NJ; ++j) { const float (&v)[4] = sum[j/NJ][j%NJ]; *(float4 *) (o + j*128) = make_float4(v[0], v[1], v[2], v[3]); }
                __threadfence();
                __syncwarp();
                if (lane == 0) { *(volatile int *) flag(team) = 1; }
            } else {
                if (i >= at.ntail + at.nmid) { // others began it: their sums. They wrote them at their beginning
                    for (int k = team - 1; ; --k) {
                        if (lane == 0) { while (*(volatile int *) flag(k) == 0) { } }
                        __syncwarp();
                        __threadfence();
                        const float * o = part(k);
#pragma unroll
                        for (int j = 0; j < NTX*NJ; ++j) {
                            float4 v;
                            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(o + j*128) : "memory");
                            float (&to)[4] = sum[j/NJ][j%NJ];
                            to[0] += v.x; to[1] += v.y; to[2] += v.z; to[3] += v.w;
                        }
                        __syncwarp();
                        if (lane == 0) { *(volatile int *) flag(k) = 0; }
                        if (l8_order::first(p, k) <= tile*ns) { break; }
                    }
                }
                int row;
                const int m = matrix(tile, row);
const int k4 = g & 3; // this lane stores the k4-th of 4 columns
#pragma unroll
                for (int x = 0; x < NTX; ++x) {
#pragma unroll
                    for (int half8 = 0; half8 < 2; ++half8) { // rows g and g + 8. With a gate both give one row
                        const int rx = row + (glu ? (pair*2 + x)*8 : (pair*2 + x)*16 + 8*half8) + (g & 4);
#pragma unroll
                        for (int j = 0; j < NJ; j += 2) {
                            if (half8 == 1 && glu) { continue; }
                            float v[4];
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float s = sum[x][j + k/2][k%2 + 2*half8];
                                v[k] = glu ? s/(1.0f + expf(-s))*sum[x][j + k/2][k%2 + 2] : s;
                            }
                            l8_turn(v, k4);
                            const int col = jt*J + j_warp + (j + k4/2)*8 + 2*t + k4%2;
                            if (col < p.ncols) { *(float4 *) (p.dst[m] + int64_t(col)*p.stride[m] + rx) = make_float4(v[0], v[1], v[2], v[3]); }
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NTX*NJ; ++j) {
#pragma unroll
                for (int l = 0; l < 4; ++l) { sum[j/NJ][j%NJ][l] = 0.0f; }
            }
        }
        st  = st1;
        use = use1;
    }
    __syncthreads();
    if (threadIdx.x == 0) { // to initialise a valid barrier again is undefined, and the next block may get the same memory
        for (int s = 0; s < NSY + L8_NW/2*L8_NSW; ++s) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(l8_sh(full + s)) : "memory"); }
    }
}

// the columns as int8 with a scale per 32 values. nstages is a multiple of L8_KO
template <int J>
__launch_bounds__(256, 1)
static __global__ void quantize_x4(const float * x, const int stride, char * y, char * yo, const int nstages, const int ncols) {
    const int lane = threadIdx.x % 32, col = blockIdx.x*8 + threadIdx.x/32, jt = col/J, c = col % J, b = lane/8;
#pragma unroll
    for (int q = 0; q < L8_KO; ++q) {
        const int stage = blockIdx.y*L8_KO + q;
        const float4 v = col < ncols ? *(const float4 *) (x + int64_t(col)*stride + stage*L8_K + 4*lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int s = 4; s > 0; s /= 2) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s)); }
        const float id = m > 0.0f ? 127.0f*l8_rcp(m) : 0.0f, yd = m*(1.0f/127.0f);
        const int a0 = l8_int(fmaf(v.x, id, L8_BIAS)), a1 = l8_int(fmaf(v.y, id, L8_BIAS)), a2 = l8_int(fmaf(v.z, id, L8_BIAS)), a3 = l8_int(fmaf(v.w, id, L8_BIAS));
        const unsigned w = __byte_perm(__byte_perm(a0, a1, 0x0040), __byte_perm(a2, a3, 0x0040), 0x5410);
        int s = (a0 - l8_int(L8_BIAS)) + (a1 - l8_int(L8_BIAS)) + (a2 - l8_int(L8_BIAS)) + (a3 - l8_int(L8_BIAS));
#pragma unroll
        for (int k = 4; k > 0; k /= 2) { s += __shfl_xor_sync(0xffffffffu, s, k); }
        const float other = __shfl_xor_sync(0xffffffffu, yd, 8);
        char * o = y + (int64_t(jt)*nstages + stage)*l8_nbytes_y(J);
        const int e = lane % 8; // word of the block: lane e/2 of a group has 2 words of block 2c, then 2 of block 2c + 1
        ((unsigned *) (o + c*L8_K + ((b/2) ^ (c & 1))*64))[(e/2)*4 + (b%2)*2 + e%2] = w;
        if (e == 0) {
            ((float *) (o + J*L8_K))[(b/2)*2*J + (c/2)*4 + (c%2)*2 + b%2] = yd;
            if (b % 2 == 0) { ((float *) (o + J*(L8_K + 16)))[(b/2)*J + l8_scale_idx(c)] = -L8_BIAS*(yd + other); }
            ((half *) (yo + (int64_t(jt)*(nstages/L8_KO) + stage/L8_KO)*l8_nbytes_o(J) + c*(8*L8_KO)))[b*L8_KO + q] = __float2half(yd*(float) s*(1.0f/16.0f));
        }
    }
}
