#pragma once
// Prompt blocks times NVFP4 weights with 4 bit inputs. The tensor core multiplies with the scales (one per 16 values on both sides) and adds up in FP32, nothing is left to do between
// the products. The inputs are block_fp4_mmq as mul_mat_q takes them, so each product is the same as there, only the order of the sums at the cuts differs.
// - 256 x 128 tiles: weights 72 bytes and columns 72 bytes per 128 values, about 13 bytes per clock and SM from the L2 cache. 128 x 128 would need 18, more than the cache gives.
// - A warp has 32 rows and all columns. The rows of a stage are one copy of the tensor copy unit straight from the rows of the file (two with a gate), the columns of 256 values
//   are one bulk copy. Many small requests are 1.4 to 3 times slower: cp.async with a row per lane, or a bulk copy per row.
//   Maps: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html (cuTensorMapEncodeTiled)
// - As many SMs as there are tiles of columns (a team) have the same rows at the same time, so the weights come from video memory once.
// - The work is cut along k between the teams. A team writes the sums of the tile that it does not end FIRST and ends the tile of the team before it LAST: no second job.
// PTX: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (mma with block scaling, ldmatrix, cp.async, cp.async.bulk, mbarrier)
#include "common.cuh"
#include "common-launch.cuh"

#include <cstdint>

static constexpr int FP4F_K    = 128;          // values of k per stage
static constexpr int FP4F_KO   = 2;            // stages of a bulk copy of columns, the work is cut at multiples of it
static constexpr int FP4F_I    = 256;          // rows of a tile. With a gate: 128 of the gate and the same 128 of up, 8 and 8 in turn
static constexpr int FP4F_J    = 128;          // columns of a tile
static constexpr int FP4F_NW   = 8;            // warps, 32 rows each
static constexpr int FP4F_NSEG = 4;
static constexpr int FP4F_SR   = 80;           // bytes of a row of a stage: 2 blocks of 36 bytes, from the 16 byte boundary before them
static constexpr int FP4F_SW   = FP4F_I*FP4F_SR;   // of all rows
static constexpr int FP4F_NSW  = 3;            // stages of weights in shared memory
static constexpr int FP4F_SC   = 144;          // bytes of a column of 256 values: 4 x 4 scales, 128 bytes of codes
static constexpr int FP4F_NSY  = 2;            // such copies of all columns in shared memory
static constexpr int FP4F_NBYTES_SHARED = FP4F_NSY*FP4F_J*FP4F_SC + FP4F_NSW*FP4F_SW + 64;
static_assert(FP4F_NBYTES_SHARED <= 99*1024, "too much shared memory");

struct alignas(64) fp4f_map { uint64_t v[16]; }; // CUtensorMap: bytes, {row length, rows}, box {FP4F_SR, FP4F_I or half of it with a gate}, not swizzled

struct fp4f_params {
    fp4f_map        map[FP4F_NSEG];   // of w
    fp4f_map        map_gate;
    const char  * w[FP4F_NSEG];     // NVFP4 rows
    const char  * w_gate;         // not nullptr: one matrix, dst = silu(w_gate x)*(w[0] x)
    const float * scale[FP4F_NSEG]; // of the whole matrix, or nullptr
    const float * scale_gate;
    float       * dst[FP4F_NSEG];
    int           stride[FP4F_NSEG]; // of the columns of dst
    int           end[FP4F_NSEG];   // first tile of rows behind this matrix, unused places too
    const char  * y;              // block_fp4_mmq [256 values of k][columns], with room for whole tiles
    const float * y_scale;        // of each column
    float       * part;           // [block][FP4F_NW][2*FP4F_J/8][32][4]
    int         * flag;           // [block][FP4F_NW], the host clears them
    int64_t row_bytes;
    int nstages, ntj, ncols, nteams;
};

static __device__ __forceinline__ unsigned fp4f_sh(const void * p) { return (unsigned) __cvta_generic_to_shared(p); }
#ifdef BLACKWELL_MMA_AVAILABLE
static __device__ __forceinline__ void fp4f_wait(uint64_t * b, const unsigned parity) {
    unsigned ok;
    do {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(fp4f_sh(b)), "r"(parity) : "memory");
    } while (!ok);
}
// whether the phase is complete, without waiting. The answer takes long, so it is asked for before it is needed
static __device__ __forceinline__ int fp4f_test(uint64_t * b, const unsigned parity) {
    int ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(fp4f_sh(b)), "r"(parity) : "memory");
    return ok;
}
// C += A*B, the scales of the 4 groups of 16 values in one register: of the row lane/4 (+ 8 for odd lanes) and of the column lane/4
static __device__ __forceinline__ void fp4f_mma4(float (&c)[4], const int (&a)[4], const int b0, const int b1, const unsigned sa, const unsigned sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
#endif // BLACKWELL_MMA_AVAILABLE

// the work of a team in the order in which it is done: the beginning of a tile that another team ends, whole tiles, the rest of a tile that another team began
struct fp4f_order {
    int s0, n, tail, ntail, nmid, mid;
    static __device__ __forceinline__ int first(const fp4f_params & p, const int team) { return int(team*(int64_t(p.end[FP4F_NSEG - 1])*p.nstages/FP4F_KO)/p.nteams)*FP4F_KO; }
    __device__ __forceinline__ void set(const fp4f_params & p, const int team) {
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
    __device__ __forceinline__ void prepare(const fp4f_params & p) {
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

// 4 values of each lane, one per column, become 4 neighbouring rows of one column: lane bits 2 and 3 are the lowest bits of the row
static __device__ __forceinline__ void fp4f_turn(float (&v)[4], const int m) {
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

struct fp4f_rows4 { int a[2][2][4]; unsigned s[2][2]; }; // tile of 16 rows, 64 values of k: codes and scales

// glu: with a gate
template <bool glu>
__launch_bounds__(FP4F_NW*32, 1)
static __global__ void mul_mat_fp4_flow(const __grid_constant__ fp4f_params p) {
#ifdef BLACKWELL_MMA_AVAILABLE
    extern __shared__ __align__(128) char smem[];
    constexpr int J = FP4F_J, NTX = 2, NJ = J/8, JG = 4, NG = NJ/JG, SY = J*FP4F_SC;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
    char     * sw   = smem + FP4F_NSY*SY;
    uint64_t * full = (uint64_t *) (sw + FP4F_NSW*FP4F_SW), * full_w = full + FP4F_NSY;
    int      * done = (int *) (full_w + FP4F_NSW), * done_w = done + FP4F_NSY;
    const int team = blockIdx.x / p.ntj, jt = blockIdx.x % p.ntj, ns = p.nstages;
    fp4f_order at;
    at.set(p, team);
    at.prepare(p);
    if (threadIdx.x == 0) {
        for (int s = 0; s < FP4F_NSY + FP4F_NSW; ++s) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fp4f_sh(full + s)) : "memory"); done[s] = 0; }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); // before another thread or the copy unit uses them
    }
    __syncthreads();
    ggml_cuda_pdl_sync();
    if (at.n <= 0) { return; }

    const auto load_y = [&](const int b) { // one thread: the columns of the stages 2b and 2b + 1 of the work
        int tile, stage;
        at.find(2*b, ns, tile, stage);
        const int st = b % FP4F_NSY;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fp4f_sh(full + st)), "r"(SY) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(fp4f_sh(smem + st*SY)), "l"(p.y + (int64_t(stage/2)*p.ncols + jt*J)*FP4F_SC), "r"(SY), "r"(fp4f_sh(full + st)) : "memory");
    };
    const auto matrix = [&](const int it, int & row) { // matrix and first row of a tile of rows
        int m = 0, begin = 0;
#pragma unroll
        for (int k = 0; k < FP4F_NSEG - 1; ++k) { if (it >= p.end[k]) { m = k + 1; begin = p.end[k]; } }
        row = (it - begin)*(glu ? FP4F_I/2 : FP4F_I);
        return m;
    };
    const auto load_w = [&](const int i) { // one thread: the rows of the i-th stage. With a gate its 128 rows, then those of up
        int tile, stage, row;
        at.find(i, ns, tile, stage);
        const int m = matrix(tile, row), st = i % FP4F_NSW, x = stage*72 - (stage & 1)*8;
        char * d = sw + st*FP4F_SW;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fp4f_sh(full_w + st)), "r"(FP4F_SW) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
            :: "r"(fp4f_sh(d)), "l"(glu ? &p.map_gate : &p.map[m]), "r"(x), "r"(row), "r"(fp4f_sh(full_w + st)) : "memory");
        if (glu) {
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                :: "r"(fp4f_sh(d + FP4F_SW/2)), "l"(&p.map[0]), "r"(x), "r"(row), "r"(fp4f_sh(full_w + st)) : "memory");
        }
    };
    // the first row of this lane in a stage: its codes, and its scales (of the row g, or g + 8 for odd lanes)
    constexpr int R16 = (glu ? 8 : 16)*FP4F_SR, R8 = (glu ? FP4F_I/2 : 8)*FP4F_SR; // from a tile of 16 rows to the next, from the row g to g + 8 of the tile
    const char * codes_w  = sw + ((glu ? warp*16 : warp*32) + g)*FP4F_SR + 4 + 4*t;
    const char * scales_w = sw + ((glu ? warp*16 : warp*32) + g)*FP4F_SR + (lane & 1)*R8;
    const auto read_w = [&](fp4f_rows4 & to, const int place, const int x) { // the tile x of 16 rows of the stage at this place into registers
#pragma unroll
        for (int f = 0; f < 2; ++f) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                to.a[x][f][r]     = *(const int *) (codes_w + place + x*R16 + r*R8 + f*36);
                to.a[x][f][r + 2] = *(const int *) (codes_w + place + x*R16 + r*R8 + f*36 + 16);
            }
            to.s[x][f] = *(const unsigned *) (scales_w + place + x*R16 + f*36);
        }
    };
    int      B [2][JG][4]; // 2 registers for each of the two 64 values
    unsigned sB[2][JG][2];
    const auto columns = [&](const int i, const int j0, const int b) {
        const char * y = smem + ((i >> 1) % FP4F_NSY)*SY;
#pragma unroll
        for (int jj = 0; jj < JG; ++jj) {
            const char * c = y + (j0 + jj)*8*FP4F_SC;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];" : "=r"(B[b][jj][0]), "=r"(B[b][jj][1]), "=r"(B[b][jj][2]), "=r"(B[b][jj][3])
                : "r"(fp4f_sh(c + (lane%8)*FP4F_SC + 16 + (i & 1)*64 + (lane/8)*16)));
            const uint2 v = *(const uint2 *) (c + g*FP4F_SC + (i & 1)*8);
            sB[b][jj][0] = v.x; sB[b][jj][1] = v.y;
        }
    };

    if (threadIdx.x == 0) { for (int b = 0; b < FP4F_NSY && 2*b < at.n; ++b) { load_y(b); } }
    if (threadIdx.x == 32) { for (int i = 0; i < FP4F_NSW && i < at.n; ++i) { load_w(i); } }
    float sum[NTX][NJ][4] = {{{0.0f}}};
    fp4f_rows4 now, next;
    int slot = 1, turn = 0; // place of the next stage of weights, and how often the places have been used, modulo 2
    int before = 0, before_w = 0, here = 1, here_w = 0;
    fp4f_wait(full_w, 0);
    read_w(next, 0, 0);
    read_w(next, 0, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) { before_w = atomicAdd(done_w, 1); }
    fp4f_wait(full, 0);
    columns(0, 0, 0);

#pragma unroll 1
    for (int i = 0; i < at.n; ++i) {
        now = next;
        const bool more = i + 1 < at.n;
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            const int b = n % 2;
            // what the next groups need. It arrives during the products of this one
            if (n + 1 < NG) {
                columns(i, (n + 1)*JG, b ^ 1);
            } else {
                if ((i & 1) && more && !here) { fp4f_wait(full + ((i + 1) >> 1) % FP4F_NSY, (((i + 1) >> 1)/FP4F_NSY) & 1); }
                columns(i + 1, 0, b ^ 1);
            }
            if (n == 0) {
                if (!(i & 1) && i > 0 && lane == 0 && before == FP4F_NW - 1) { // this warp was the last one that has read the columns before: the next copy into their place
                    const int old = (i >> 1) - 1;
                    done[old % FP4F_NSY] = 0;
                    if (2*(old + FP4F_NSY) < at.n) { load_y(old + FP4F_NSY); }
                }
                if (lane == 0 && before_w == FP4F_NW - 1) { // the last one that has read the rows of this stage
                    done_w[i % FP4F_NSW] = 0;
                    if (i + FP4F_NSW < at.n) { load_w(i + FP4F_NSW); }
                }
                here_w = fp4f_test(full_w + slot, turn);
            }
            if (n == 1 && more && !here_w) { fp4f_wait(full_w + slot, turn); }
            if (n == 1 || n == 2)          { read_w(next, slot*FP4F_SW + (~i & 1)*8, n - 1); }
            if (n == 2 && (i & 1) && more) { here = fp4f_test(full + ((i + 1) >> 1) % FP4F_NSY, (((i + 1) >> 1)/FP4F_NSY) & 1); }
            if (n == 3 && more) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) { before_w = atomicAdd(done_w + slot, 1); }
            }
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int jj = 0; jj < JG; ++jj)
#pragma unroll
                    for (int x = 0; x < NTX; ++x) { fp4f_mma4(sum[x][n*JG + jj], now.a[x][f], B[b][jj][2*f], B[b][jj][2*f + 1], now.s[x][f], sB[b][jj][f]); }
        }
        if (++slot == FP4F_NSW) { slot = 0; turn ^= 1; }
        if (i & 1) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // these reads come before the next bulk copy
            __syncwarp();
            if (lane == 0) { before = atomicAdd(done + (i >> 1) % FP4F_NSY, 1); }
        }

        int tile, stage;
        at.find(i, ns, tile, stage);
        const bool tile_ends = stage + 1 == ns;
        if (tile_ends || !more || i + 1 == at.ntail) {
            const auto part = [&](const int k) { return p.part + ((int64_t(k)*p.ntj + jt)*FP4F_NW + warp)*(NTX*NJ*32*4) + 4*lane; };
            const auto flag = [&](const int k) { return p.flag + (k*p.ntj + jt)*FP4F_NW + warp; };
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
                        if (fp4f_order::first(p, k) <= tile*ns) { break; }
                    }
                }
                int row;
                const int m = matrix(tile, row);
                const int k4 = g & 3; // this lane stores the k4-th of 4 columns
                const float * scale = glu ? p.scale_gate : p.scale[m];
                const float sg = scale ? *scale : 1.0f, su = glu && p.scale[0] ? *p.scale[0] : 1.0f;
#pragma unroll
                for (int j = 0; j < NJ; j += 2) {
                    float yc[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) { const int col = jt*J + (j + k/2)*8 + 2*t + k%2; yc[k] = col < p.ncols ? p.y_scale[col] : 0.0f; }
#pragma unroll
                    for (int x = 0; x < NTX; ++x) {
#pragma unroll
                        for (int half8 = 0; half8 < 2; ++half8) { // rows g and g + 8. With a gate both give one row
                            if (half8 == 1 && glu) { continue; }
                            float v[4];
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float s = sum[x][j + k/2][k%2 + 2*half8]*sg*yc[k];
                                v[k] = glu ? s/(1.0f + expf(-s))*(sum[x][j + k/2][k%2 + 2]*su*yc[k]) : s;
                            }
                            fp4f_turn(v, k4);
                            const int rx = row + (glu ? (warp*2 + x)*8 : (warp*2 + x)*16 + 8*half8) + (g & 4), col = jt*J + (j + k4/2)*8 + 2*t + k4%2;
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
    }
    __syncthreads();
    if (threadIdx.x == 0) { // to initialise a valid barrier again is undefined, and the next block may get the same memory
        for (int s = 0; s < FP4F_NSY + FP4F_NSW; ++s) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(fp4f_sh(full + s)) : "memory"); }
    }
#else
    NO_DEVICE_CODE;
#endif // BLACKWELL_MMA_AVAILABLE
}
