#pragma once

// experts-half: the products of the experts in FP16 with sums in 16 bit. For blocks of the prompt on Blackwell (compute capability 12.0).
//
// mul_mat_q and experts-flow multiply 8 bit numbers and close the books in FP32 after every 32 values of k, because each 32 values have their own
// scale. That costs more than the products: 13 to 24 % of the INT8 peak is left on an RTX 5090. Here scale and offset go into the weights while they
// are unpacked to FP16, and the inputs are FP16 with one scale (a power of two) per row. So 64 products are added in 16 bit, at 512 products per clock
// and SM (with sums in 32 bit a GeForce card does only 256), and then go to a 32 bit total. The error against exact arithmetic is 4 to 8 % of that of
// the 8 bit way (real tensors of Qwen4-35B-A3B), but the bits are others.
//
// - Four warps only load (cp.async, one mbarrier per stage), 8 warps multiply 16 rows each with all columns of a tile. Nothing is unpacked twice.
// - Only columns that are there are multiplied, in groups of 16. A tile has up to 128.
// - A block runs until the list of tiles is empty and loads the next tile during the products of this one.
// - The rows of the inputs are not sorted by expert: the loading warp finds them through the ids. The rows of a prompt block stay in the L2 cache.
//
// i8: the same kernel with 8 bit numbers. Weights and inputs get ONE scale per 128 values, so the tensor core adds 128 products as integers and the books
// are closed once per 128. A stage has 128 values in place of 64 and takes as long. The error is about twice that of mul_mat_q (which rounds only the
// inputs, with a scale per 32), so this is a choice and not a free gain. ICEPICK_ON=experts-i8
//
// mma.sync, cp.async, mbarrier: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (9.7.16.5.14, 9.7.10.28, 9.7.15.16)

#include "common-float.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "mbarrier.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#include <type_traits>

static constexpr int EXH_I  = 128; // rows of weights per tile
static constexpr int EXH_J  = 128; // most columns per tile
static constexpr int EXH_NW = 8;   // warps that multiply
static constexpr int EXH_NL = 4;   // warps that load, one for each quarter of an SM. One alone brings about 6 bytes per clock, the L2 cache gives 15
static constexpr int EXH_NQ = 4;   // tiles whose numbers are in shared memory
static constexpr int EXH_XS = EXH_J*(128 + 4); // bytes of a stage of the columns: 64 values each in FP16, or 128 in INT8 and their scale

// kw: values of k per stage of weights, bs: their bytes, pieces of 16 bytes, ns and nx: stages of weights and of columns in shared memory
template <ggml_type type> struct exh_traits;
template <> struct exh_traits<GGML_TYPE_Q4_K> { static constexpr int kw = 256, bs = 144, pieces =  9, ns = 2, nx = 3, zero =   8, codes = 16; };
template <> struct exh_traits<GGML_TYPE_Q5_K> { static constexpr int kw = 256, bs = 176, pieces = 11, ns = 2, nx = 3, zero =  16, codes = 48; };
// this one is copied from the multiple of 16 bytes before the stage
template <> struct exh_traits<GGML_TYPE_Q6_K> { static constexpr int kw = 256, bs = 210, pieces = 14, ns = 2, nx = 2, zero =  32, codes =  0; };

// written by the loading warp for each stage of weights
struct exh_head {
    int n;    // columns, -1: no more tiles
    int it;
    int par;  // which of the two lists of ids
    int mis;  // bytes between a multiple of 16 and the first row
};


// a tile, from the first loading warp to the others
struct exh_item {
    int64_t w;   // from the start of a matrix to the first value of the tile
    int n, it, par, mis;
};

template <ggml_type type> static constexpr __host__ __device__ int exh_nbytes_shared() {
    using T = exh_traits<type>;
    return T::ns*EXH_I*16*T::pieces + T::nx*EXH_XS + 2*EXH_J*12 + T::ns*(int) sizeof(exh_head) + 2*(T::ns + T::nx)*8 + EXH_NQ*(8 + (int) sizeof(exh_item));
}

struct exh_params {
    const char * x;       // weights, for a GLU those of up
    const char * x_gate;
    const uint16_t * y;   // rows in FP16, see exh_rows
    const float * y_scale; // one per row, i8: one per 128 values
    const float * factor;  // experts-sum: of each row of the inputs, the share of the expert in units of the sum of its token. Else nullptr
    int n_used;
    const int32_t * ids_dst;
    const ggml_cuda_mm_id_tile_spec * tiles; // without empty ones
    const int * n_tiles;
    int  * next;          // the next item of the list
    void * dst;
    int64_t row_bytes;
    int64_t expert_bytes;
    int k;
    int nti;
    int row_div;          // several results read one row
    int stride_dst;
    ggml_glu_op glu_op;
    float glu_limit;
};

static __device__ __forceinline__ void exh_ldmatrix(uint32_t (&r)[4], const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(exh_sh(p)) : "memory");
}
// c = a*b + c, everything FP16
static __device__ __forceinline__ void exh_mma(uint32_t (&c)[2], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static constexpr float EXH_BIAS = 12582912.0f; // 1.5*2^23: an integer sum that starts at its bits is already a float
// c = a*b + c, 8 bit numbers and 32 bit sums
static __device__ __forceinline__ void exh_mma_i8(int (&c)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ float exh_rcp(const float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// 4 codes c below 256, one per byte: the int8 numbers (c*f + o)/256 - 128. Both in 1/256, o has the 128 and a half in it. Each 16 bits stay in range
static __device__ __forceinline__ uint32_t exh_scale4(const uint32_t codes, const uint32_t f, const uint32_t o2) {
    const uint32_t ev = (codes & 0x00FF00FFu)*f + o2, od = ((codes >> 8) & 0x00FF00FFu)*f + o2;
    return __byte_perm(ev, od, 0x7351) ^ 0x80808080u;
}
// the factor and the offset for that from the value a*c + b of a code
static __device__ __forceinline__ void exh_factors(uint32_t & f, uint32_t & o2, const float a, const float b, const float iz) {
    f = __float_as_uint(fmaf(a, 256.0f*iz, EXH_BIAS)) - 0x4B400000u; // may be negative, the sum below is right modulo 2^32
    const uint32_t o = __float_as_uint(fmaf(b, 256.0f*iz, EXH_BIAS + 128.5f*256.0f));
    o2 = (o - 0x4B400000u)*0x00010001u;
}
static __device__ __forceinline__ half2    exh_h2(const uint32_t v) { return *(const half2 *) &v; }
static __device__ __forceinline__ uint32_t exh_u4(const half2 v) { return *(const uint32_t *) &v; }
static __device__ __forceinline__ uint32_t exh_dup(const float v) { return exh_u4(__floats2half2_rn(v, v)); }

// 4 codes below 64, one per byte: the values a*(code - zero) + o. 0x6400 + code is the FP16 number 1024 + code
template <int zero, bool has_offset>
static __device__ __forceinline__ void exh_values(uint32_t & lo, uint32_t & hi, const uint32_t codes, const uint32_t a, const uint32_t o) {
    constexpr uint32_t z = 0x64006400u + zero*0x00010001u; // 1024 + zero twice
    const half2 l = __hsub2(exh_h2(__byte_perm(codes, 0x64646464u, 0x4140)), exh_h2(z));
    const half2 h = __hsub2(exh_h2(__byte_perm(codes, 0x64646464u, 0x4342)), exh_h2(z));
    if constexpr (has_offset) {
        lo = exh_u4(__hfma2(l, exh_h2(a), exh_h2(o)));
        hi = exh_u4(__hfma2(h, exh_h2(a), exh_h2(o)));
    } else {
        lo = exh_u4(__hmul2(l, exh_h2(a)));
        hi = exh_u4(__hmul2(h, exh_h2(a)));
    }
}

// which 32 values of a block of 256 the pair p of products of the quarter c needs: the 4 bit parts of 32 values lie in the same 32 bytes as those of
// 32 others, the next ones for Q4_K and Q5_K, those 64 further for Q6_K
template <ggml_type type> static __device__ __forceinline__ int exh_group(const int c, const int p) {
    return type == GGML_TYPE_Q6_K ? c + (c/2)*2 + 2*p : 2*c + p;
}

// sum: the results of the experts of a token are added up here, see exh_units
template <ggml_type type, bool has_fusion, typename dst_t, bool i8, bool sum>
__launch_bounds__((EXH_NW + EXH_NL)*32, 1)
static __global__ void mul_mat_experts_half(const exh_params p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    using T = exh_traits<type>;
    constexpr int WS = 16*T::pieces;   // bytes from row to row in shared memory
    constexpr int WB = EXH_I*WS;       // of a stage
    constexpr int NX = T::nx, NS = T::ns, KS = i8 ? 128 : 64, NC = T::kw/KS;

    extern __shared__ __align__(128) char exh_smem[];
    char     * sx     = exh_smem;
    char     * sw     = sx + NX*EXH_XS;
    int      * s_ids  = (int *) (sw + NS*WB);
    float    * s_scl  = (float *) (s_ids + 2*EXH_J);
    int      * s_row  = (int *) (s_scl + 2*EXH_J);
    exh_head * heads  = (exh_head *) (s_row + 2*EXH_J);
    uint64_t * full_w = (uint64_t *) (heads + NS), * empty_w = full_w + NS, * full_x = empty_w + NS, * empty_x = full_x + NX, * full_q = empty_x + NX;
    exh_item * items  = (exh_item *) (full_q + EXH_NQ);

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int nsb  = p.k/T::kw;
    constexpr int I_dst = has_fusion ? EXH_I/2 : EXH_I;

    if (threadIdx.x == 0) {
        for (int s = 0; s < NS; ++s) { exh_init(full_w + s, EXH_NL*32 + 1); exh_init(empty_w + s, EXH_NW); }
        for (int s = 0; s < NX;     ++s) { exh_init(full_x + s, EXH_NL*32); exh_init(empty_x + s, EXH_NW); }
        for (int s = 0; s < EXH_NQ; ++s) { exh_init(full_q + s, 1); }
    }
    __syncthreads();

    if (warp >= EXH_NW) {
        const int  loader = warp - EXH_NW, tl = loader*32 + lane;
        const bool first  = loader == 0;
        typedef exh_item item_t;
        int nw = 0, nx = 0, nq = 0;
        const int n_items = *p.n_tiles*p.nti;
        int ahead = tl == 0 ? atomicAdd(p.next, 1) : 0; // the number of the tile after the next one is on its way
        const auto fetch = [&](item_t & m) {
            // the first warp finds the tile and its columns, the others wait for that
            const int st = nq % EXH_NQ, phase = (nq/EXH_NQ) & 1, par = nq % 2;
            ++nq;
            if (!first) {
                exh_wait(full_q + st, phase);
                m = items[st];
                return;
            }
            const auto share = [&]() {
                if (lane == 0) { items[st] = m; }
                __syncwarp();
                if (lane == 0) { exh_arrive(full_q + st); }
            };
            const int item = __shfl_sync(0xffffffffu, ahead, 0);
            if (item >= n_items) {
                m.n = -1;
                share();
                return;
            }
            if (lane == 0) { ahead = atomicAdd(p.next, 1); }
            const ggml_cuda_mm_id_tile_spec ts = p.tiles[item / p.nti];
            m.it  = item % p.nti;
            m.n   = ts.col_high - ts.col_low;
            m.par = par;
            const int64_t off = int64_t(ts.expert)*p.expert_bytes + int64_t(m.it)*I_dst*p.row_bytes;
            m.mis = (int) ((uintptr_t) (p.x + off) % 16);
            m.w   = off;
            int id[EXH_J/32];
#pragma unroll
            for (int l = 0; l < EXH_J/32; ++l) { id[l] = 32*l + lane < m.n ? p.ids_dst[ts.col_low + 32*l + lane] : 0; }
            float sc[EXH_J/32];
            int  row[EXH_J/32];
#pragma unroll
            for (int l = 0; l < EXH_J/32; ++l) {
                row[l] = id[l]/p.row_div;
                sc[l]  = i8 ? 1.0f : p.y_scale[row[l]];
                if (sum) { sc[l] *= p.factor[row[l]]; }
            }
            // a tile has two stages of weights or more, and NS - 1 of them can be ahead: the tile that had this half of the lists is done when the stage
            // is empty that the first weights go to
            if (nw >= NS) { exh_wait(empty_w + nw % NS, (nw/NS - 1) & 1); }
#pragma unroll
            for (int l = 0; l < EXH_J/32; ++l) {
                s_ids[m.par*EXH_J + 32*l + lane] = sum ? id[l]/p.n_used : id[l];
                s_scl[m.par*EXH_J + 32*l + lane] = sc[l];
                s_row[m.par*EXH_J + 32*l + lane] = row[l];
            }
            share();
        };
        const auto load_w = [&](const item_t & m, const int sb) {
            const int st = nw % NS;
            if (nw >= NS) { exh_wait(empty_w + st, (nw/NS - 1) & 1); }
            if (tl == 0) {
                exh_head h;
                h.n = m.n; h.it = m.it; h.par = m.par; h.mis = m.mis;
                heads[st] = h;
            }
            if (m.n >= 0) {
                // lanes next to each other take pieces next to each other: a copy instruction for 32 different cache lines costs as much as 32 lines
                char * d = sw + st*WB + 16*tl;
#pragma unroll 4
                for (int q = tl; q < EXH_I*T::pieces; q += EXH_NL*32, d += EXH_NL*512) {
                    const int i = q / T::pieces, k = q % T::pieces;
                    const char * s = (has_fusion && (i/8) % 2 ? p.x_gate : p.x) + m.w + sb*T::bs + (has_fusion ? (i/16)*8 + i % 8 : i)*p.row_bytes;
                    if constexpr (T::bs % 16 != 0) { s = (const char *) ((uintptr_t) s & ~(uintptr_t) 15); }
                    exh_copy16(d, s + 16*k);
                }
            }
            exh_copies_arrive(full_w + st);
            __syncwarp(); // head and lists are written
            if (tl == 0) { exh_arrive(full_w + st); }
            ++nw;
        };
        const auto load_x = [&](const item_t & m, const int sb, const int c0, const int c1) {
            for (int c = c0; c < c1; ++c) {
                const int st = nx % NX;
                if (nx >= NX) { exh_wait(empty_x + st, (nx/NX - 1) & 1); }
                const int    k  = lane % 8; // piece of 16 bytes
                const int    kv = T::kw*sb + KS*c; // first value of k
                const char * s0 = i8 ? (const char *) p.y + kv + 16*k : (const char *) (p.y + T::kw*sb) + 64*exh_group<type>(c, k/4) + 16*(k % 4);
#pragma unroll 4
                for (int j = tl/8; j < m.n; j += EXH_NL*4) {
                    // neighbouring columns have their pieces in different banks
                    exh_copy16(sx + st*EXH_XS + j*128 + 16*(k ^ (j % 8)), s0 + int64_t(s_row[m.par*EXH_J + j])*p.k*(i8 ? 1 : 2));
                }
                if (i8 && tl < m.n) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(exh_sh(sx + st*EXH_XS + EXH_J*128 + 4*tl)), "l"(p.y_scale + int64_t(s_row[m.par*EXH_J + tl])*(p.k/128) + kv/128) : "memory");
                }
                exh_copies_arrive(full_x + st);
                ++nx;
            }
        };
        item_t now, then;
        fetch(now);
        load_w(now, 0);
        while (now.n >= 0) {
            for (int sb = 0; sb < nsb; ++sb) {
                // The place of the next weights is free when the block of 256 before this one is done. NX - 1 stages of columns can be asked for before that,
                // so they come first: else every fourth stage would wait for all of its way from the L2 cache
                constexpr int early = NC > NX - 1 ? NX - 1 : NC;
                load_x(now, sb, 0, early);
                if (sb + 1 < nsb) {
                    load_w(now, sb + 1);
                } else {
                    fetch(then);
                    load_w(then, 0);
                }
                load_x(now, sb, early, NC);
            }
            now = then;
        }
        return;
    }

    const int g = lane/4, t = lane % 4;
    int nw = 0, nx = 0;
    while (true) {
        exh_wait(full_w + nw % NS, (nw/NS) & 1);
        const exh_head h = heads[nw % NS];
        if (h.n < 0) {
            return;
        }

        float total[EXH_J/8][4];
#pragma unroll
        for (int j = 0; j < EXH_J/8; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) { total[j][l] = 0.0f; }

        for (int sb = 0; sb < nsb; ++sb) {
            if (sb > 0) { exh_wait(full_w + nw % NS, (nw/NS) & 1); }
            const char * w = sw + (nw % NS)*WB;

            // what the 256 values of the rows g and g + 8 of this warp have in common
            uint4 hd[2];
            uint32_t qh5[4];
            const char * r6[2];
            float d6[2];
            uint32_t s6[2][4];
            if constexpr (type == GGML_TYPE_Q6_K) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = warp*16 + g + 8*r;
                    r6[r] = w + row*WS + (h.mis + row*(int) (p.row_bytes % 16) + sb*T::bs) % 16;
                    d6[r] = __half2float(*(const half *) (r6[r] + 208));
#pragma unroll
                    for (int l = 0; l < 4; ++l) { // 2 bytes behind a multiple of 4 in every second block
                        const uint16_t * s = (const uint16_t *) (r6[r] + 192 + 4*l);
                        s6[r][l] = s[0] | ((uint32_t) s[1] << 16);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < 2; ++r) { hd[r] = *(const uint4 *) (w + (warp*16 + g + 8*r)*WS); }
                if constexpr (type == GGML_TYPE_Q5_K) { exh_ldmatrix(qh5, w + (warp*16 + lane % 16)*WS + 16 + 16*(lane/16)); }
            }

#pragma unroll 1
            for (int c = 0; c < NC; ++c) {
                uint32_t A[4][4]; // products of 16 values each, i8: of 32 values
                float    dA[2];   // i8: scale of the 128 values of a row
                if constexpr (i8) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        uint32_t v[4][2]; // codes: 32 values, the bytes 4t to 4t + 3 and 16 + 4t to 19 + 4t
                        constexpr int NG = type == GGML_TYPE_Q6_K ? 8 : 4;
                        float a[NG], b[NG], z = 0.0f; // value of a code: a*code + b
                        if constexpr (type == GGML_TYPE_Q6_K) {
#pragma unroll
                            for (int part = 0; part < 2; ++part) {
#pragma unroll
                                for (int s = 0; s < 2; ++s) {
                                    const uint16_t * l2 = (const uint16_t *) (r6[r] + 64*c + 32*part + 16*s + 4*t);
                                    const uint16_t * h2 = (const uint16_t *) (r6[r] + 128 + 32*c + 16*s + 4*t);
                                    const uint32_t ql = l2[0] | ((uint32_t) l2[1] << 16), qh = h2[0] | ((uint32_t) h2[1] << 16);
                                    v[part    ][s] = ( ql       & 0x0F0F0F0Fu) | (((qh >> (2*part    )) & 0x03030303u) << 4);
                                    v[part + 2][s] = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> (2*part + 4)) & 0x03030303u) << 4);
                                }
                            }
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                a[n] = d6[r]*(float) (int8_t) (s6[r][2*c + n/4] >> (8*(n % 4)));
                                b[n] = -32.0f*a[n];
                                z    = fmaxf(z, 32.0f*fabsf(a[n]));
                            }
                        } else {
                            const float2 dm = __half22float2(*(const half2 *) &hd[r].x);
                            constexpr float top = type == GGML_TYPE_Q5_K ? 31.0f : 15.0f;
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const uint32_t ls = c == 0 ? (hd[r].y >> (8*n)) & 63 : ((hd[r].w >> (8*n    )) & 15) | (((hd[r].y >> (8*n + 6)) & 3) << 4);
                                const uint32_t lm = c == 0 ? (hd[r].z >> (8*n)) & 63 : ((hd[r].w >> (8*n + 4)) & 15) | (((hd[r].z >> (8*n + 6)) & 3) << 4);
                                a[n] = dm.x*(float) ls;
                                b[n] = -dm.y*(float) lm;
                                z    = fmaxf(z, fmaxf(fabsf(b[n]), fabsf(fmaf(top, a[n], b[n]))));
                            }
                        }
                        const float iz = z > 0.0f ? 127.0f*exh_rcp(z) : 0.0f;
                        dA[r] = z*(1.0f/127.0f);
                        if constexpr (type != GGML_TYPE_Q6_K) {
                            uint32_t q[2][2];
#pragma unroll
                            for (int e = 0; e < 2; ++e) {
#pragma unroll
                                for (int s = 0; s < 2; ++s) { q[e][s] = *(const uint32_t *) (w + (warp*16 + g + 8*r)*WS + T::codes + 64*c + 32*e + 16*s + 4*t); }
                            }
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
#pragma unroll
                                for (int s = 0; s < 2; ++s) {
                                    v[n][s] = (n % 2 ? q[n/2][s] >> 4 : q[n/2][s]) & 0x0F0F0F0Fu;
                                    if constexpr (type == GGML_TYPE_Q5_K) { v[n][s] |= ((qh5[2*s + r] >> (4*c + n)) & 0x01010101u) << 4; }
                                }
                            }
                        }
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            uint32_t f, o2;
                            if constexpr (type != GGML_TYPE_Q6_K) { exh_factors(f, o2, a[n], b[n], iz); }
#pragma unroll
                            for (int s = 0; s < 2; ++s) {
                                if constexpr (type == GGML_TYPE_Q6_K) { exh_factors(f, o2, a[2*n + s], b[2*n + s], iz); }
                                A[n][2*s + r] = exh_scale4(v[n][s], f, o2);
                            }
                        }
                    }
                } else if constexpr (type == GGML_TYPE_Q6_K) {
                    const int half_k = c/2, part = c % 2;
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
#pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            const uint16_t * l2 = (const uint16_t *) (r6[r] + 64*half_k + 32*part + 16*s + 4*t);
                            const uint16_t * h2 = (const uint16_t *) (r6[r] + 128 + 32*half_k + 16*s + 4*t);
                            const uint32_t ql = l2[0] | ((uint32_t) l2[1] << 16), qh = h2[0] | ((uint32_t) h2[1] << 16);
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                const uint32_t v = ((n ? ql >> 4 : ql) & 0x0F0F0F0Fu) | (((qh >> (2*part + 4*n)) & 0x03030303u) << 4);
                                const int      i = 2*exh_group<type>(c, n) + s; // scale of 16 values
                                const float    a = d6[r]*(float) (int8_t) (s6[r][i/4] >> (8*(i % 4)));
                                exh_values<T::zero, false>(A[2*n + s][r], A[2*n + s][2 + r], v, exh_dup(a), 0);
                            }
                        }
                    }
                } else {
                    uint32_t q[4]; // row g or g + 8 (bit 0), the first or the second 16 bytes (bit 1)
                    exh_ldmatrix(q, w + (warp*16 + lane % 16)*WS + T::codes + 32*c + 16*(lane/16));
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float2 dm = __half22float2(*(const half2 *) &hd[r].x);
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            const int b = exh_group<type>(c, n), b4 = 8*(b % 4);
                            // the 6 bit scales as in unpack_scales_q45_K
                            const uint32_t ls = b < 4 ? (hd[r].y >> b4) & 63 : ((hd[r].w >> b4      ) & 15) | (((hd[r].y >> (b4 + 6)) & 3) << 4);
                            const uint32_t lm = b < 4 ? (hd[r].z >> b4) & 63 : ((hd[r].w >> (b4 + 4)) & 15) | (((hd[r].z >> (b4 + 6)) & 3) << 4);
                            const float a = dm.x*(float) ls;
                            const float o = fmaf((float) T::zero, a, -dm.y*(float) lm);
                            const uint32_t a2 = exh_dup(a), o2 = exh_dup(o);
#pragma unroll
                            for (int s = 0; s < 2; ++s) {
                                uint32_t v = (n ? q[2*s + r] >> 4 : q[2*s + r]) & 0x0F0F0F0Fu;
                                if constexpr (type == GGML_TYPE_Q5_K) { v |= ((qh5[2*s + r] >> b) & 0x01010101u) << 4; }
                                exh_values<T::zero, true>(A[2*n + s][r], A[2*n + s][2 + r], v, a2, o2);
                            }
                        }
                    }
                }

                const char * x = sx + (nx % NX)*EXH_XS;
                exh_wait(full_x + nx % NX, (nx/NX) & 1);
                // NE tiles of 8 columns: their products do not depend on each other, so the tensor core has work while a sum waits for the one before
                const auto columns = [&](auto ne_, const int jj, float (&to)[4][4]) {
                    constexpr int NE = decltype(ne_)::value;
                    if constexpr (i8) {
                        int acc[NE][4];
#pragma unroll
                        for (int e = 0; e < NE; ++e) { acc[e][0] = acc[e][1] = acc[e][2] = acc[e][3] = 0x4B400000; } // EXH_BIAS
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            uint4 B[NE];
#pragma unroll
                            for (int e = 0; e < NE; ++e) { B[e] = *(const uint4 *) (x + ((jj + e)*8 + g)*128 + 16*((4*n + t) ^ g)); }
#pragma unroll
                            for (int e = 0; e < NE; ++e) { exh_mma_i8(acc[e], A[2*n + 0], B[e].x, B[e].y); }
#pragma unroll
                            for (int e = 0; e < NE; ++e) { exh_mma_i8(acc[e], A[2*n + 1], B[e].z, B[e].w); }
                        }
#pragma unroll
                        for (int e = 0; e < NE; ++e) {
                            const float2 dB = ((const float2 *) (x + EXH_J*128))[(jj + e)*4 + t]; // of the columns 2t and 2t + 1
#pragma unroll
                            for (int l = 0; l < 4; ++l) { to[e][l] = fmaf(__int_as_float(acc[e][l]) - EXH_BIAS, dA[l/2]*(l % 2 ? dB.y : dB.x), to[e][l]); }
                        }
                        return;
                    }
                    uint32_t acc[NE][2];
#pragma unroll
                    for (int e = 0; e < NE; ++e) { acc[e][0] = acc[e][1] = 0; }
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        uint4 B[NE];
#pragma unroll
                        for (int e = 0; e < NE; ++e) { B[e] = *(const uint4 *) (x + ((jj + e)*8 + g)*128 + 16*((4*n + t) ^ g)); }
#pragma unroll
                        for (int e = 0; e < NE; ++e) { exh_mma(acc[e], A[2*n + 0], B[e].x, B[e].y); }
#pragma unroll
                        for (int e = 0; e < NE; ++e) { exh_mma(acc[e], A[2*n + 1], B[e].z, B[e].w); }
                    }
#pragma unroll
                    for (int e = 0; e < NE; ++e) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const float2 v = __half22float2(exh_h2(acc[e][r]));
                            to[e][2*r + 0] += v.x;
                            to[e][2*r + 1] += v.y;
                        }
                    }
                };
#pragma unroll
                for (int jj = 0; jj < EXH_J/8; jj += 4) {
                    if (jj*8 < h.n) {
                        if (h.n > jj*8 + 16) {
                            columns(std::integral_constant<int, 4>(), jj, *(float (*)[4][4]) &total[jj]);
                        } else {
                            columns(std::integral_constant<int, 2>(), jj, *(float (*)[4][4]) &total[jj]);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) { exh_arrive(empty_x + nx % NX); }
                ++nx;
            }

            if (sb + 1 == nsb) {
                dst_t * d = (dst_t *) p.dst + int64_t(h.it)*I_dst + warp*(has_fusion ? 8 : 16) + g;
#pragma unroll
                for (int jj = 0; jj < EXH_J/8; ++jj) {
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int j = 8*jj + 2*t + l;
                        if (j < h.n) {
                            const float s = s_scl[h.par*EXH_J + j];
                            dst_t *     o = d + int64_t(s_ids[h.par*EXH_J + j])*p.stride_dst;
                            const float a = total[jj][l]*s, b = total[jj][2 + l]*s;
                            if constexpr (sum) {
                                atomicAdd((int *) o + 0, __float2int_rn(a));
                                atomicAdd((int *) o + 8, __float2int_rn(b));
                            } else if constexpr (has_fusion) {
                                o[0] = ggml_cuda_cast<dst_t>(ggml_cuda_op_glu_single(p.glu_op, /*gate =*/ b, /*up =*/ a, p.glu_limit));
                            } else {
                                o[0] = ggml_cuda_cast<dst_t>(a);
                                o[8] = ggml_cuda_cast<dst_t>(b);
                            }
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) { exh_arrive(empty_w + nw % NS); }
            ++nw;
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// The rows of the inputs in FP16, the largest value of a row between 64 and 128: then 64 products with weights below 8 cannot leave the range of FP16.
// The order inside 32 values is the one in which the threads of a tensor instruction want them: pieces of 16 bytes with the values 4t to 4t + 3 and
// 16 + 4t to 19 + 4t.
struct exh_rows_params {
    const void * x;
    int64_t stride; // values from row to row
    uint16_t * y;
    float * y_scale;
    int n_rows;
    int k;
};

// k/8 threads per row, 256 or 512 per block
template <typename src_t>
__launch_bounds__(512)
static __global__ void exh_rows(const exh_rows_params p) {
    extern __shared__ float exh_max[];
    const int per_row = p.k/8;             // threads
    const int r   = threadIdx.x/per_row, i = threadIdx.x % per_row;
    const int row = blockIdx.x*(blockDim.x/per_row) + r;
    float v[8], m = 0.0f;
    if (row < p.n_rows) {
        const src_t * s = (const src_t *) p.x + int64_t(row)*p.stride + (i/4)*32 + (i % 4)*4;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            v[l] = ggml_cuda_cast<float>(s[l + (l/4)*12]);
            m = fmaxf(m, fabsf(v[l]));
        }
    }
#pragma unroll
    for (int l = 1; l < 32; l *= 2) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l)); }
    const int warp = threadIdx.x/32, nw = per_row/32;
    if (threadIdx.x % 32 == 0) { exh_max[warp] = m; }
    __syncthreads();
    for (int l = 0; l < nw; ++l) { m = fmaxf(m, exh_max[r*nw + l]); }
    if (row < p.n_rows) {
        // the power of two above the largest value, over 128
        const uint32_t e  = (__float_as_uint(m) >> 23) + 1;
        const bool     ok = e > 8 && e < 254;
        const float scale = ok ? __uint_as_float((e - 7) << 23) : 1.0f, inv = ok ? __uint_as_float((254 - (e - 7)) << 23) : (m > 0.0f && e <= 8 ? 0.0f : 1.0f);
        uint4 o;
        o.x = exh_u4(__floats2half2_rn(v[0]*inv, v[1]*inv));
        o.y = exh_u4(__floats2half2_rn(v[2]*inv, v[3]*inv));
        o.z = exh_u4(__floats2half2_rn(v[4]*inv, v[5]*inv));
        o.w = exh_u4(__floats2half2_rn(v[6]*inv, v[7]*inv));
        ((uint4 *) (p.y + int64_t(row)*p.k))[i] = o;
        if (i == 0) { p.y_scale[row] = scale; }
    }
}

// Which rows each expert gets, and the tiles, in one pass: a block counts the ids in shared memory and deals out the places. mm_ids_helper gives each
// expert a block that reads the whole list, 23 us for 1,024 tokens with 8 experts each on an RTX 5090, for any size of the block of the prompt.
// The order of the rows of an expert is not fixed. No result depends on it.
struct exh_plan_params {
    const int32_t * ids;
    int stride;            // values from token to token
    int n_tokens;
    int n_used;
    int n_experts;
    int32_t * ids_dst;
    ggml_cuda_mm_id_tile_spec * tiles;
    int * n_tiles;         // and behind it the counter of the items
    void * dst;            // the rows of skipped places (id -1) become 0
    int n_dst;
    int64_t stride_dst;
};

template <typename dst_t>
__launch_bounds__(1024, 1)
static __global__ void exh_plan(const exh_plan_params p) {
    extern __shared__ int exh_count[];
    int * at = exh_count + p.n_experts, * at_tile = at + p.n_experts;
    const int tid = threadIdx.x, n = p.n_tokens*p.n_used;
    const auto id = [&](const int i) { return p.ids[int64_t(i / p.n_used)*p.stride + i % p.n_used]; };
    if (tid == 0) { p.n_tiles[1] = 0; }
    for (int e = tid; e < p.n_experts; e += 1024) { exh_count[e] = 0; }
    __syncthreads();
    for (int i = tid; i < n; i += 4*1024) {
        int e[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) { e[l] = i + l*1024 < n ? id(i + l*1024) : -1; }
#pragma unroll
        for (int l = 0; l < 4; ++l) { if (e[l] >= 0) { atomicAdd(exh_count + e[l], 1); } }
    }
    __syncthreads();
    if (tid == 0) {
        int rows = 0, tiles = 0;
        for (int e = 0; e < p.n_experts; ++e) {
            at[e]      = rows;
            at_tile[e] = tiles;
            rows      += exh_count[e];
            tiles     += (exh_count[e] + EXH_J - 1)/EXH_J;
        }
        p.n_tiles[0] = tiles;
    }
    __syncthreads();
    for (int e = tid; e < p.n_experts; e += 1024) {
        const int low = at[e], high = low + exh_count[e];
        for (int c = low, k = 0; c < high; c += EXH_J, ++k) { p.tiles[at_tile[e] + k] = { e, c, min(c + EXH_J, high), 0 }; }
    }
    __syncthreads();
    for (int i = tid; i < n; i += 4*1024) {
        int e[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) { e[l] = i + l*1024 < n ? id(i + l*1024) : -2; }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (e[l] >= 0) {
                p.ids_dst[atomicAdd(at + e[l], 1)] = i + l*1024;
            } else if (e[l] == -1) {
                dst_t * d = (dst_t *) p.dst + int64_t(i + l*1024)*p.stride_dst;
                for (int r = 0; r < p.n_dst; ++r) { d[r] = ggml_cuda_cast<dst_t>(0.0f); }
            }
        }
    }
}

// The rows of the inputs in INT8 with one scale per 128 values. Pieces of 16 bytes: of 64 values, a thread of a tensor instruction wants 4t to 4t + 3 and
// 16 + 4t to 19 + 4t of the first and of the second 32
template <typename src_t>
__launch_bounds__(512)
static __global__ void exh_rows_i8(const exh_rows_params p) {
    // 32 threads have 128 values of one row
    const int lane = threadIdx.x % 32, per_row = p.k/128, part = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    const int row = part / per_row, kb = part % per_row;
    if (row >= p.n_rows) { return; }
    const src_t * s = (const src_t *) p.x + int64_t(row)*p.stride + kb*128 + 4*lane;
    float v[4], m = 0.0f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        v[l] = ggml_cuda_cast<float>(s[l]);
        m = fmaxf(m, fabsf(v[l]));
    }
#pragma unroll
    for (int l = 1; l < 32; l *= 2) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l)); }
    const float inv = m > 0.0f ? 127.0f/m : 0.0f;
    uint32_t o = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) { o |= (__float_as_uint(fmaf(v[l], inv, EXH_BIAS)) & 0xFFu) << (8*l); }
    // lane: values 4*lane of 128, so 32 values h = lane/8, inside them u = lane % 8: 4t with t = u % 4 in the half u/4
    const int h = lane/8, u = lane % 8;
    ((uint32_t *) ((char *) p.y + int64_t(row)*p.k + kb*128))[(h/2)*16 + (u % 4)*4 + (h % 2)*2 + u/4] = o;
    if (lane == 0) { p.y_scale[int64_t(row)*per_row + kb] = m*(1.0f/127.0f); }
}

// experts-sum: the 8 results of a token have 64 KB, and the next job only adds them up with the shares of the router. For a block of 4,096 tokens that are
// 268 MB written to video memory and read again. So the kernel adds each result to the row of its token at once. The order in which the SMs come is not
// fixed, so the sums are integers: their result does not depend on the order. The unit of a token is a power of two, 2^18 below the largest value of its
// inputs, and the results stay below 2^13 times that value (|w*h| <= norm of a row of weights * sqrt(512) * largest value).
// The memory plan may give dst the memory of the shares, so dst becomes 0 in a job of its own behind exh_units.
struct exh_sum_params {
    const float * y_scale; // of the inputs: 1 per row in FP16, 1 per 128 values in INT8
    int n_scales;          // per row
    float to_max;          // the largest value of a row in units of its scale
    const float * shares;  // [n_used, n_tokens]
    float * factor;        // [n_used, n_tokens]
    float * unit;          // [n_tokens]
    float * dst;
    int64_t stride_dst;
    int n_dst;
    int n_used;
    int n_tokens;
};

// 8 tokens per block, a warp for each
__launch_bounds__(256)
static __global__ void exh_units(const exh_sum_params p) {
    const int t = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x % 32, n = p.n_used*p.n_scales;
    if (t >= p.n_tokens) { return; }
    float m = 0.0f;
    for (int k = lane; k < n; k += 32) { m = fmaxf(m, p.y_scale[int64_t(t)*n + k]); }
#pragma unroll
    for (int l = 1; l < 32; l *= 2) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l)); }
    const int   e    = min(max((int) (__float_as_uint(m*p.to_max) >> 23) + 1, 60), 200) - 18; // 2^(exponent + 1)/2^18
    const float unit = __uint_as_float((uint32_t) e << 23), inv = __uint_as_float((uint32_t) (254 - e) << 23);
    if (lane < p.n_used) { p.factor[int64_t(t)*p.n_used + lane] = p.shares[int64_t(t)*p.n_used + lane]*inv; }
    if (lane == 0) { p.unit[t] = unit; }
}

// the integers of dst as floats, in place. A block has one token
__launch_bounds__(256)
static __global__ void exh_units_end(const exh_sum_params p) {
    const int t = blockIdx.x;
    const float unit = p.unit[t];
    for (int k = threadIdx.x; k < p.n_dst/4; k += blockDim.x) {
        float * o = p.dst + int64_t(t)*p.stride_dst + 4*k;
        const int4 v = *(const int4 *) o;
        *(float4 *) o = make_float4((float) v.x*unit, (float) v.y*unit, (float) v.z*unit, (float) v.w*unit);
    }
}
