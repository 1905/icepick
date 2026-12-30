#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "../ggml-icepick.h"
#include "icepick-cards.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}


#if defined(AMPERE_MMA_AVAILABLE) && !defined(GGML_USE_HIP)
#define GDN_CHUNKS_AVAILABLE
#endif

// gdn_single works on 16 tokens at a time, and most of the time of such a chunk goes into things that do not depend on the state:
// q and k as BF16 pairs, the products K K^T and Q K^T, the inverse, the prefix sum of the gates. Every one of the 4 blocks of a
// head did all of it for itself, one chunk after the other. gdn_chunks_prepare does it once for all chunks at the same time.
// gdn_chunks then only runs through the chunks: it copies the next one while it computes the current one.
// Every number is computed with the same operations in the same order as in gdn_single.
constexpr int GDN_CHUNK = 16; // tokens

// one chunk and head, in global memory and in shared memory
struct alignas(16) gdn_chunk_head {
    matrix<GDN_CHUNK, GDN_CHUNK> p, inverse;
    float decay[GDN_CHUNK]; // exp(prefix[t])
    float tail [GDN_CHUNK]; // exp(prefix[valid - 1] - prefix[t])
    float beta [GDN_CHUNK];
    float last;             // exp(prefix[valid - 1])
    float pad[3];
};
// one chunk and head of q and k
struct alignas(16) gdn_chunk_qk {
    matrix<GDN_CHUNK, D> q, k;
};
static_assert(sizeof(gdn_chunk_head) % 16 == 0 && sizeof(gdn_chunk_qk) % 16 == 0, "copied in pieces of 16 bytes");

struct alignas(16) gdn_prepare_head {
    gdn_chunk_head out;
    float lower[GDN_CHUNK * GDN_CHUNK], prefix[GDN_CHUNK];
};

template <int NH> struct alignas(16) gdn_prepare_shared {
    gdn_chunk_qk     qk;
    gdn_prepare_head h[NH];
};

template <int V> struct alignas(16) gdn_chunks_shared {
    struct alignas(16) input {
        gdn_chunk_qk   qk;
        gdn_chunk_head h;
        float          v[GDN_CHUNK * V];
    } in[2];
    matrix<GDN_CHUNK, V> delta;
    union {
        matrix<D, V>         state;
        matrix<GDN_CHUNK, V> solved;
    } scratch;
};

#ifdef GDN_CHUNKS_AVAILABLE
static __device__ __forceinline__ void gdn_copy_16(void * dst, const void * src, const int nbytes, const int tid, const int nthreads) {
#pragma unroll 1
    for (int i = tid; i < nbytes / 16; i += nthreads) {
        ((int4 *) dst)[i] = ((const int4 *) src)[i];
    }
}
#endif // GDN_CHUNKS_AVAILABLE

#ifdef GDN_CHUNKS_AVAILABLE
// RMS_NORM and SCALE of a row, x are the 4 values of this lane. The operations and roundings of gated_delta_net_cuda with a prologue
static __device__ __forceinline__ float4 gdn_prologue_row(const float4 x, const float eps, const float qk_scale) {
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(tmp / 128 + eps);
    float4 r = make_float4(scale * x.x, scale * x.y, scale * x.z, scale * x.w);
    r.x *= qk_scale;
    r.y *= qk_scale;
    r.z *= qk_scale;
    r.w *= qk_scale;
    return r;
}
#endif // GDN_CHUNKS_AVAILABLE

// grid: heads of q and k, chunks. NH: heads of v for each head of q and k
template <int NH, bool prologue>
static __global__ __launch_bounds__(256, 2) void gdn_chunks_prepare(
        const ggml_cuda_gdn_mma_args<float> a, const ggml_cuda_gdn_chunks_prologue pro,
        gdn_chunk_qk * __restrict__ out_qk, gdn_chunk_head * __restrict__ out_h) {
#ifdef GDN_CHUNKS_AVAILABLE
    constexpr int C = GDN_CHUNK, N = 8, warp_size = 32, warps = 8;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &    s     = *reinterpret_cast<gdn_prepare_shared<NH> *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int hk    = blockIdx.x;
    const int chunk = blockIdx.y;
    const int64_t t0    = (int64_t) chunk * C;
    const int     valid = min((int64_t) C, a.n_tokens - t0);

#pragma unroll
    for (int j = 0; j < C / warps; ++j) {
        const int t = warp + warps * j;
        const int d = 4 * lane;
        float4 q = make_float4(0, 0, 0, 0);
        float4 k = q;
        if (t < valid) {
            const int64_t off = hk * a.sq1 + (t0 + t) * a.sq2 + d;
            q = *reinterpret_cast<const float4 *>(a.q + off);
            k = *reinterpret_cast<const float4 *>(a.k + off);
            if constexpr (prologue) {
                q = gdn_prologue_row(q, pro.eps, pro.qk_scale);
                k = gdn_prologue_row(k, pro.eps, pro.qk_scale);
                if (chunk == 0 && t < pro.n_part) {
                    float * dk = pro.part_dst[0] + t * pro.part_nb2[0] + hk * D + d;
                    dk[0] = k.x;
                    dk[1] = k.y;
                    dk[2] = k.z;
                    dk[3] = k.w;
                }
            }
        }
        s.qk.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
        s.qk.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
        s.qk.k.store2(t, d, make_float2(k.x, k.y));
        s.qk.k.store2(t, d + 2, make_float2(k.z, k.w));
    }
    if constexpr (prologue) {
        if (chunk == 0) {
#pragma unroll 1
            for (int i = tid; i < pro.n_part * NH * D; i += warps * warp_size) {
                const int t = i / (NH * D), h = hk + (i / D) % NH * a.H_k, v = i % D;
                pro.part_dst[1][t * pro.part_nb2[1] + h * D + v] = a.v[t * a.sv2 + h * a.sv1 + v];
            }
        }
    }
    if (warp < NH) {
        auto &        o    = s.h[warp];
        const int64_t goff = (hk + warp * a.H_k) * a.sb1;
        const int     t    = lane;
        float         g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
        float         beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
        if constexpr (prologue) {
            if (t < valid) {
                const int h = hk + warp * a.H_k;
                beta = 1.0f / (1.0f + expf(-beta));
                const float alpha = g + pro.dt[h];
                g = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * pro.a[h];
                if (chunk == 0 && t < pro.n_part) {
                    pro.part_dst[2][t * pro.part_nb2[2] + h] = g;
                    pro.part_dst[3][t * pro.part_nb2[3] + h] = beta;
                }
            }
        }
#pragma unroll
        for (int offset = 1; offset < warp_size; offset *= 2) {
            const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
            if (lane >= offset) {
                g += previous;
            }
        }
        if (t < C) {
            o.prefix[t]   = g;
            o.out.beta[t] = beta;
        }
    }
    __syncthreads();

    // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
    if (warp < 2 * (C / N)) {
        const bool gram = warp < C / N;
        const int  c    = (warp % (C / N)) * N;
        acc        x;
        if (gram) {
            product<D>(x, s.qk.k, s.qk.k, 0, c);
        } else {
            product<D>(x, s.qk.q, s.qk.k, 0, c);
        }
#pragma unroll
        for (int n = 0; n < NH; ++n) {
            auto & o = s.h[n];
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(o.prefix[rr] - o.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        o.lower[rr * C + cc] = v * o.out.beta[rr];
                    }
                } else {
                    o.out.p.store(rr, cc, v);
                }
            }
        }
    } else if (warp < 2 * (C / N) + NH && lane < C) {
        auto &      o    = s.h[warp - 2 * (C / N)];
        const float last = o.prefix[valid - 1];
        o.out.decay[lane] = expf(o.prefix[lane]);
        o.out.tail[lane]  = expf(last - o.prefix[lane]);
        if (lane == 0) {
            o.out.last = expf(last);
        }
    }
    gdn_copy_16(out_qk + chunk * a.H_k + hk, &s.qk, sizeof(gdn_chunk_qk), tid, warps * warp_size);
    __syncthreads();

    // inverse = (I + A)^-1 by forward substitution
#pragma unroll 1
    for (int i = warp; i < C * NH; i += warps) {
        auto &    o   = s.h[i / C];
        const int row = i % C;
        float     x   = lane == row ? 1.f : (lane < row ? -o.lower[row * C + lane] : 0.f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = ggml_cuda_shfl(x, pivot, warp_size);
            if (lane < pivot) {
                x -= xp * o.lower[pivot * C + lane];
            }
        }
        if (lane < C) {
            o.out.inverse.store(row, lane, x);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int n = 0; n < NH; ++n) {
        gdn_copy_16(out_h + chunk * a.H + hk + n * a.H_k, &s.h[n].out, sizeof(gdn_chunk_head), tid, warps * warp_size);
    }
#else
    GGML_UNUSED_VARS(a, pro, out_qk, out_h);
    NO_DEVICE_CODE;
#endif // GDN_CHUNKS_AVAILABLE
}

// Each block owns V columns of the state of a head, as in gdn_single.
template <int V>
static __global__ __launch_bounds__(256, 1) void gdn_chunks(
        const ggml_cuda_gdn_mma_args<float> a, const gdn_chunk_qk * in_qk, const gdn_chunk_head * in_h) {
#ifdef GDN_CHUNKS_AVAILABLE
    constexpr int C = GDN_CHUNK, N = 8, warp_size = 32, warps = 8;
    constexpr int VT = V / N; // tiles of 8 columns
    static_assert(2 * VT == warps && D % V == 0, "one warp per tile of Q S and of K S");
    extern __shared__ __align__(128) unsigned char bytes[];
    using shared_t = gdn_chunks_shared<V>;
    auto &    s     = *reinterpret_cast<shared_t *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = blockIdx.x / (D / V);
    const int hk    = h % (int) a.H_k;
    const int v0    = slice * V;

    const int64_t soff     = (int64_t) h * D * D;
    const int     n_chunks = (a.n_tokens + C - 1) / C;
    float *       out      = a.dst + (int64_t) h * D + v0;

    constexpr int state_tiles = (D / 16) * VT;
    constexpr int PER_WARP    = state_tiles / warps;
    acc           state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps, r = (ti / VT) * 16, c = (ti % VT) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    const auto load_chunk = [&](const int chunk) {
        constexpr int n_qk = sizeof(gdn_chunk_qk) / 16, n_h = sizeof(gdn_chunk_head) / 16, n_row = V * sizeof(float) / 16;
        constexpr int n    = n_qk + n_h + C * n_row;
        static_assert(sizeof(typename shared_t::input) == n * 16, "no gaps");
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(&s.in[chunk % 2]);
        const char * src_qk = (const char *) (in_qk + (int64_t) chunk * a.H_k + hk);
        const char * src_h  = (const char *) (in_h  + (int64_t) chunk * a.H   + h);
        const float * src_v = a.v + h * a.sv1 + v0;
#pragma unroll
        for (int l0 = 0; l0 < n; l0 += warps * warp_size) {
            const int l = l0 + tid;
            if (l < n_qk) {
                cp_async_cg_16<0>(dst + 16 * l, src_qk + 16 * l);
            } else if (l < n_qk + n_h) {
                cp_async_cg_16<0>(dst + 16 * l, src_h + 16 * (l - n_qk));
            } else if (l < n) {
                const int     lv = l - n_qk - n_h;
                const int64_t t  = (int64_t) chunk * C + lv / n_row;
                if (t < a.n_tokens) {
                    cp_async_cg_16<0>(dst + 16 * l, src_v + t * a.sv2 + 4 * (lv % n_row));
                }
            }
        }
    };
    load_chunk(0);
    cp_async_commit_group();

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int64_t t0    = (int64_t) chunk * C;
        const int     valid = min((int64_t) C, a.n_tokens - t0);
        const auto &  in    = s.in[chunk % 2];
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / VT) * 16, (ti % VT) * N);
        }
        cp_async_wait_all();
        __syncthreads();

        // nobody reads the chunk before this one any more
        if (chunk + 1 < n_chunks) {
            load_chunk(chunk + 1);
        }
        cp_async_commit_group();

        // delta = beta * (v - decay * K S), base output = decay * Q S
        const int  c      = (warp % VT) * N;
        const bool with_q = warp < VT;
        acc        base_output;
        {
            acc x;
            if (with_q) {
                product<D, false, true>(x, in.qk.q, s.scratch.state, 0, c);
            } else {
                product<D, false, true>(x, in.qk.k, s.scratch.state, 0, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   t     = acc::get_i(i);
                const int   v     = c + acc::get_j(i);
                const float decay = in.h.decay[t];
                if (with_q) {
                    base_output.x[i] = decay * x.x[i];
                } else {
                    const float vv = t < valid ? in.v[t * V + v] : 0.f;
                    s.delta.store(t, v, in.h.beta[t] * (vv - decay * x.x[i]));
                }
            }
        }
        __syncthreads();

        // solved = inverse * delta
        if (!with_q) {
            acc x;
            product<C, false, true>(x, in.h.inverse, s.delta, 0, c);
            store(s.scratch.solved, x, 0, c);
        }
        __syncthreads();

        // out = base output + P * solved
        if (with_q) {
            acc x;
            product<C, false, true>(x, in.h.p, s.scratch.solved, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output.x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
#pragma unroll
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int   t = i / V;
            const int   v = i % V;
            const int   j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * in.h.tail[t]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= in.h.last;
            }
            product<C, true, true>(state[j], in.qk.k, s.delta, (ti / VT) * 16, (ti % VT) * N);
        }
        // the state goes to shared memory at the start of the next chunk, where nothing of this phase is read
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps, r = (ti / VT) * 16, c = (ti % VT) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a, in_qk, in_h);
    NO_DEVICE_CODE;
#endif // GDN_CHUNKS_AVAILABLE
}

// gdn-half: gdn_chunks with 32 tokens per step in place of 16, and one FP16 product with 16 bit sums in place of three BF16 products with 32 bit sums.
// A GeForce card adds up in 32 bit at half speed and BF16 has no other form, so the three take six times as long. The state stays FP32 in registers. For
// the products it is scaled by a power of two that follows the largest value of state and v. It rounds in another way than gdn_chunks: FP16 has 11 bits,
// the pair of BF16 numbers about 16. So a block is 0.07 % from the CPU, gdn_chunks 0.0007 %. Off unless ICEPICK_ON lists gdn-half
constexpr int GDN_HALF_C = 32; // tokens per step, the lanes of a warp

template <int R, int C> struct hmatrix {
    half d[R * C];
    static __device__ __forceinline__ int index(int r, int c) { return matrix<R, C>::index(r, c); }
    __device__ __forceinline__ void store2(int r, int c, float x, float y) { *reinterpret_cast<half2 *>(d + index(r, c)) = __floats2half2_rn(x, y); }
    __device__ __forceinline__ void store(int r, int c, float x) { d[index(r, c)] = __float2half(x); }
};

struct alignas(16) gdn_half_head {
    hmatrix<GDN_HALF_C, GDN_HALF_C> p, inverse;
    float decay[GDN_HALF_C]; // exp(prefix[t])
    float tail [GDN_HALF_C]; // exp(prefix[valid - 1] - prefix[t])
    float beta [GDN_HALF_C];
    float last;              // exp(prefix[valid - 1])
    float v_max;             // largest value of v
    float pad[2];
};
struct alignas(16) gdn_half_qk {
    hmatrix<GDN_HALF_C, D> q, k;
};
static_assert(sizeof(gdn_half_head) % 16 == 0 && sizeof(gdn_half_qk) % 16 == 0, "copied in pieces of 16 bytes");

template <int NH> struct alignas(16) gdn_half_prepare_shared {
    gdn_half_qk qk;
    struct alignas(16) {
        gdn_half_head out;
        float lower[GDN_HALF_C * GDN_HALF_C], prefix[GDN_HALF_C], v_max[8];
    } h[NH];
};

template <int V> struct alignas(16) gdn_half_shared {
    struct alignas(16) input {
        gdn_half_qk   qk;
        gdn_half_head h;
        float         v[GDN_HALF_C * V];
    } in[2];
    hmatrix<GDN_HALF_C, V> delta;
    union {
        hmatrix<D, V>          state;
        hmatrix<GDN_HALF_C, V> solved;
    } scratch;
    float s_max[2][8];
};

#ifdef GDN_CHUNKS_AVAILABLE
// x = A*B^T for 16 rows and 8 columns, 4 values per lane as in tile<16, 8, float>. The sum over K values stays in 16 bit
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
static __device__ __forceinline__ void gdn_half_product(float (&x)[4], const hmatrix<AR, AC> & a, const hmatrix<BR, BC> & b, const int row, const int col) {
    uint32_t c[2] = { 0, 0 };
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        tile<16, 8, half2> ta;
        tile< 8, 8, half2> tb;
        if constexpr (TA) {
            load_ldmatrix_trans_swizzled<AC / 2>(ta, reinterpret_cast<const half2 *>(a.d), k * (AC / 2) + row / 2);
        } else {
            load_ldmatrix_swizzled<AC / 2>(ta, reinterpret_cast<const half2 *>(a.d), row * (AC / 2) + k / 2);
        }
        if constexpr (TB) {
            load_ldmatrix_trans_swizzled<BC / 2>(tb, reinterpret_cast<const half2 *>(b.d), k * (BC / 2) + col / 2);
        } else {
            load_ldmatrix_swizzled<BC / 2>(tb, reinterpret_cast<const half2 *>(b.d), col * (BC / 2) + k / 2);
        }
        const int * ai = (const int *) ta.x;
        const int * bi = (const int *) tb.x;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
            : "+r"(c[0]), "+r"(c[1]) : "r"(ai[0]), "r"(ai[1]), "r"(ai[2]), "r"(ai[3]), "r"(bi[0]), "r"(bi[1]));
    }
    const float2 r0 = __half22float2(*reinterpret_cast<const half2 *>(&c[0])), r1 = __half22float2(*reinterpret_cast<const half2 *>(&c[1]));
    x[0] = r0.x; x[1] = r0.y; x[2] = r1.x; x[3] = r1.y;
}

static __device__ __forceinline__ float gdn_warp_max(float m) {
#pragma unroll
    for (int l = 1; l < 32; l *= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, l));
    }
    return m;
}
#endif // GDN_CHUNKS_AVAILABLE

// gdn_chunks_prepare for 32 tokens
template <int NH, bool prologue>
static __global__ __launch_bounds__(256, 1) void gdn_half_prepare(
        const ggml_cuda_gdn_mma_args<float> a, const ggml_cuda_gdn_chunks_prologue pro, gdn_half_qk * __restrict__ out_qk, gdn_half_head * __restrict__ out_h) {
#ifdef GDN_CHUNKS_AVAILABLE
    constexpr int C = GDN_HALF_C, N = 8, warp_size = 32, warps = 8;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto &    s     = *reinterpret_cast<gdn_half_prepare_shared<NH> *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int hk    = blockIdx.x;
    const int chunk = blockIdx.y;
    const int64_t t0    = (int64_t) chunk * C;
    const int     valid = min((int64_t) C, a.n_tokens - t0);

#pragma unroll
    for (int j = 0; j < C / warps; ++j) {
        const int t = warp + warps * j;
        const int d = 4 * lane;
        float4 q = make_float4(0, 0, 0, 0);
        float4 k = q;
        if (t < valid) {
            const int64_t off = hk * a.sq1 + (t0 + t) * a.sq2 + d;
            q = *reinterpret_cast<const float4 *>(a.q + off);
            k = *reinterpret_cast<const float4 *>(a.k + off);
            if constexpr (prologue) {
                q = gdn_prologue_row(q, pro.eps, pro.qk_scale);
                k = gdn_prologue_row(k, pro.eps, pro.qk_scale);
                if (chunk == 0 && t < pro.n_part) {
                    float * dk = pro.part_dst[0] + t * pro.part_nb2[0] + hk * D + d;
                    dk[0] = k.x;
                    dk[1] = k.y;
                    dk[2] = k.z;
                    dk[3] = k.w;
                }
            }
        }
        s.qk.q.store2(t, d, q.x * a.scale, q.y * a.scale);
        s.qk.q.store2(t, d + 2, q.z * a.scale, q.w * a.scale);
        s.qk.k.store2(t, d, k.x, k.y);
        s.qk.k.store2(t, d + 2, k.z, k.w);
#pragma unroll
        for (int n = 0; n < NH; ++n) {
            float4 v = make_float4(0, 0, 0, 0);
            if (t < valid) {
                v = *reinterpret_cast<const float4 *>(a.v + (hk + n * a.H_k) * a.sv1 + (t0 + t) * a.sv2 + d);
            }
            const float m = gdn_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            if (lane == 0) {
                s.h[n].v_max[warp] = j == 0 ? m : fmaxf(m, s.h[n].v_max[warp]);
            }
        }
    }
    if constexpr (prologue) {
        if (chunk == 0) {
#pragma unroll 1
            for (int i = tid; i < pro.n_part * NH * D; i += warps * warp_size) {
                const int t = i / (NH * D), h = hk + (i / D) % NH * a.H_k, v = i % D;
                pro.part_dst[1][t * pro.part_nb2[1] + h * D + v] = a.v[t * a.sv2 + h * a.sv1 + v];
            }
        }
    }
    if (warp < NH) {
        auto &        o    = s.h[warp];
        const int64_t goff = (hk + warp * a.H_k) * a.sb1;
        const int     t    = lane;
        float         g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
        float         beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
        if constexpr (prologue) {
            if (t < valid) {
                const int h = hk + warp * a.H_k;
                beta = 1.0f / (1.0f + expf(-beta));
                const float alpha = g + pro.dt[h];
                g = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * pro.a[h];
                if (chunk == 0 && t < pro.n_part) {
                    pro.part_dst[2][t * pro.part_nb2[2] + h] = g;
                    pro.part_dst[3][t * pro.part_nb2[3] + h] = beta;
                }
            }
        }
#pragma unroll
        for (int offset = 1; offset < warp_size; offset *= 2) {
            const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
            if (lane >= offset) {
                g += previous;
            }
        }
        o.prefix[t]   = g;
        o.out.beta[t] = beta;
    }
    __syncthreads();

    // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay): 2 x 2 x 4 tiles
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const bool gram = part == 0;
        const int  r = (warp / 4) * 16, c = (warp % 4) * N;
        float x[4];
        if (gram) {
            gdn_half_product<D>(x, s.qk.k, s.qk.k, r, c);
        } else {
            gdn_half_product<D>(x, s.qk.q, s.qk.k, r, c);
        }
#pragma unroll
        for (int n = 0; n < NH; ++n) {
            auto & o = s.h[n];
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x[i] * expf(o.prefix[rr] - o.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        o.lower[rr * C + cc] = v * o.out.beta[rr];
                    }
                } else {
                    o.out.p.store(rr, cc, v);
                }
            }
        }
    }
    if (warp < NH) {
        auto &      o    = s.h[warp];
        const float last = o.prefix[valid - 1];
        o.out.decay[lane] = expf(o.prefix[lane]);
        o.out.tail[lane]  = expf(last - o.prefix[lane]);
        if (lane == 0) {
            float m = 0.0f;
            for (int w = 0; w < warps; ++w) {
                m = fmaxf(m, o.v_max[w]);
            }
            o.out.last  = expf(last);
            o.out.v_max = m;
        }
    }
    gdn_copy_16(out_qk + chunk * a.H_k + hk, &s.qk, sizeof(gdn_half_qk), tid, warps * warp_size);
    __syncthreads();

    // inverse = (I + A)^-1 by forward substitution
#pragma unroll 1
    for (int i = warp; i < C * NH; i += warps) {
        auto &    o   = s.h[i / C];
        const int row = i % C;
        float     x   = lane == row ? 1.f : (lane < row ? -o.lower[row * C + lane] : 0.f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = ggml_cuda_shfl(x, pivot, warp_size);
            if (lane < pivot) {
                x -= xp * o.lower[pivot * C + lane];
            }
        }
        o.out.inverse.store(row, lane, x);
    }
    __syncthreads();
#pragma unroll 1
    for (int n = 0; n < NH; ++n) {
        gdn_copy_16(out_h + chunk * a.H + hk + n * a.H_k, &s.h[n].out, sizeof(gdn_half_head), tid, warps * warp_size);
    }
#else
    GGML_UNUSED_VARS(a, pro, out_qk, out_h);
    NO_DEVICE_CODE;
#endif // GDN_CHUNKS_AVAILABLE
}

// Each block owns V columns of the state of a head, as in gdn_chunks
template <int V>
static __global__ __launch_bounds__(256, 1) void gdn_half(const ggml_cuda_gdn_mma_args<float> a, const gdn_half_qk * in_qk, const gdn_half_head * in_h) {
#ifdef GDN_CHUNKS_AVAILABLE
    constexpr int C = GDN_HALF_C, N = 8, warp_size = 32, warps = 8, NE = acc::ne;
    constexpr int VT = V / N;
    static_assert(2 * VT == warps && D % V == 0 && C == 32, "one warp per column of tiles of Q S and of K S");
    extern __shared__ __align__(128) unsigned char bytes[];
    using shared_t = gdn_half_shared<V>;
    auto &    s     = *reinterpret_cast<shared_t *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = blockIdx.x / (D / V);
    const int hk    = h % (int) a.H_k;
    const int v0    = slice * V;

    const int64_t soff     = (int64_t) h * D * D;
    const int     n_chunks = (a.n_tokens + C - 1) / C;
    float *       out      = a.dst + (int64_t) h * D + v0;

    constexpr int PER_WARP = (D / 16) * VT / warps;
    float         state[PER_WARP][NE];
    const auto own_max = [&]() {
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                m = fmaxf(m, fabsf(state[j][i]));
            }
        }
        return gdn_warp_max(m);
    };
    const auto all_max = [&](const int which) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            m = fmaxf(m, s.s_max[which][w]);
        }
        return m;
    };
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps, r = (ti / VT) * 16, c = (ti % VT) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            state[j][i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    const auto load_chunk = [&](const int chunk) {
        constexpr int n_qk = sizeof(gdn_half_qk) / 16, n_h = sizeof(gdn_half_head) / 16, n_row = V * sizeof(float) / 16;
        constexpr int n    = n_qk + n_h + C * n_row;
        static_assert(sizeof(typename shared_t::input) == n * 16, "no gaps");
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(&s.in[chunk % 2]);
        const char * src_qk = (const char *) (in_qk + (int64_t) chunk * a.H_k + hk);
        const char * src_h  = (const char *) (in_h  + (int64_t) chunk * a.H   + h);
        const float * src_v = a.v + h * a.sv1 + v0;
#pragma unroll
        for (int l0 = 0; l0 < n; l0 += warps * warp_size) {
            const int l = l0 + tid;
            if (l < n_qk) {
                cp_async_cg_16<0>(dst + 16 * l, src_qk + 16 * l);
            } else if (l < n_qk + n_h) {
                cp_async_cg_16<0>(dst + 16 * l, src_h + 16 * (l - n_qk));
            } else if (l < n) {
                const int     lv = l - n_qk - n_h;
                const int64_t t  = (int64_t) chunk * C + lv / n_row;
                if (t < a.n_tokens) {
                    cp_async_cg_16<0>(dst + 16 * l, src_v + t * a.sv2 + 4 * (lv % n_row));
                }
            }
        }
    };
    load_chunk(0);
    cp_async_commit_group();

    // The scale of a step has to be known before the state goes to shared memory: from the largest value of the state two steps ago and of v since then.
    // The largest number is then about 64, so a state may still grow 1,000 times until FP16 ends.
    float v_now = in_h[h].v_max, v_next = n_chunks > 1 ? in_h[a.H + h].v_max : 0.0f, v_old = 0.0f, v_older = 0.0f;
    {
        const float m = own_max();
        if (lane == 0) {
            s.s_max[0][warp] = m;
            s.s_max[1][warp] = m;
        }
    }
    __syncthreads();
    float s_old = all_max(0);

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int64_t t0    = (int64_t) chunk * C;
        const int     valid = min((int64_t) C, a.n_tokens - t0);
        const auto &  in    = s.in[chunk % 2];

        const float    most = fmaxf(fmaxf(s_old, v_now), fmaxf(v_old, v_older));
        const uint32_t e    = min(max(__float_as_uint(most) >> 23, 40u), 220u) - 5; // 2^(exponent + 1)/64
        const float    unit = __uint_as_float(e << 23), inv = __uint_as_float((254 - e) << 23);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
#pragma unroll
            for (int i = 0; i < NE; i += 2) {
                s.scratch.state.store2((ti / VT) * 16 + acc::get_i(i), (ti % VT) * N + acc::get_j(i), state[j][i] * inv, state[j][i + 1] * inv);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        // nobody reads the chunk before this one any more
        if (chunk + 1 < n_chunks) {
            load_chunk(chunk + 1);
        }
        cp_async_commit_group();
        v_older = v_old;
        v_old   = v_now;
        v_now   = v_next;
        v_next  = chunk + 2 < n_chunks ? in_h[(int64_t) (chunk + 2) * a.H + h].v_max : 0.0f;
        s_old   = all_max((chunk + 1) % 2); // of the state that this step started with

        // delta = beta * (v - decay * K S), base output = decay * Q S
        const int  c      = (warp % VT) * N;
        const bool with_q = warp < VT;
        float      base[2][NE];
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            float x[4];
            if (with_q) {
                gdn_half_product<D, false, true>(x, in.qk.q, s.scratch.state, rt * 16, c);
            } else {
                gdn_half_product<D, false, true>(x, in.qk.k, s.scratch.state, rt * 16, c);
            }
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                const int   t     = rt * 16 + acc::get_i(i);
                const float decay = in.h.decay[t];
                if (with_q) {
                    base[rt][i] = decay * x[i];
                } else {
                    const int   v  = c + acc::get_j(i);
                    const float vv = t < valid ? in.v[t * V + v] * inv : 0.f;
                    s.delta.store(t, v, in.h.beta[t] * (vv - decay * x[i]));
                }
            }
        }
        __syncthreads();

        // solved = inverse * delta
        {
            float     x[4];
            const int r = (warp / VT) * 16;
            gdn_half_product<C, false, true>(x, in.h.inverse, s.delta, r, c);
#pragma unroll
            for (int i = 0; i < NE; i += 2) {
                s.scratch.solved.store2(r + acc::get_i(i), c + acc::get_j(i), x[i], x[i + 1]);
            }
        }
        __syncthreads();

        // out = base output + P * solved
        if (with_q) {
#pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                float x[4];
                gdn_half_product<C, false, true>(x, in.h.p, s.scratch.solved, rt * 16, c);
#pragma unroll
                for (int i = 0; i < NE; ++i) {
                    const int t = rt * 16 + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    if (t < valid) {
                        out[(t0 + t) * a.H * D + v] = (base[rt][i] + x[i]) * unit;
                    }
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
#pragma unroll
        for (int i = tid; i < C * V / 2; i += warps * warp_size) {
            const int    t = i / (V / 2);
            const int    v = 2 * (i % (V / 2));
            const float2 x = __half22float2(*reinterpret_cast<const half2 *>(s.scratch.solved.d + s.scratch.solved.index(t, v)));
            s.delta.store2(t, v, x.x * in.h.tail[t], x.y * in.h.tail[t]);
        }
        const float last = in.h.last;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            float     x[4];
            gdn_half_product<C, true, true>(x, in.qk.k, s.delta, (ti / VT) * 16, (ti % VT) * N);
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                state[j][i] = state[j][i] * last + x[i] * unit;
            }
        }
        const float m = own_max();
        if (lane == 0) {
            s.s_max[chunk % 2][warp] = m;
        }
        // the state goes to shared memory at the start of the next chunk, where nothing of this phase is read
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps, r = (ti / VT) * 16, c = (ti % VT) * N;
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j][i];
        }
    }
#else
    GGML_UNUSED_VARS(a, in_qk, in_h);
    NO_DEVICE_CODE;
#endif // GDN_CHUNKS_AVAILABLE
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

constexpr int GDN_CHUNKS_V  = 32;
constexpr int GDN_CHUNKS_NH = 2;

bool ggml_cuda_gdn_chunks_supported(int device, const ggml_cuda_gdn_mma_args<float> & a) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, a);
    return false;
#else
    static const bool off = icepick_off("gdn-chunks");

    // tuned for prompt blocks of one sequence on Blackwell
    const int cc = ggml_cuda_info().devices[device].cc;
    if (off || !ggml_cuda_icepick_card(cc) || !a.state_out || a.n_seqs != 1 || a.H != GDN_CHUNKS_NH * a.H_k ||
            a.n_tokens < 256 || a.n_tokens > INT_MAX / 2) {
        return false;
    }
    // Qwen4-35B-A3B: 128 blocks, and only one fits into an SM (160 registers). With 64 to 127 SMs (RTX 3090: 82) some SMs take two, one after the other, where
    // gdn_single has two at the same time. Not measured there yet, ICEPICK_OFF=gdn-chunks goes back to gdn_single
    const gdn_path path = select_gdn_mma_path(device, a);
    if (path != gdn_path::slice32_one_block && !(path == gdn_path::slice32_two_blocks && ggml_cuda_icepick_ampere_ada(cc))) {
        return false;
    }
    // read with cp.async and as vectors of 4 values
    for (const uintptr_t x : { (uintptr_t) a.q, (uintptr_t) a.k, (uintptr_t) a.v, uintptr_t(a.sq1 * 4), uintptr_t(a.sq2 * 4), uintptr_t(a.sv1 * 4), uintptr_t(a.sv2 * 4) }) {
        if (x % 16 != 0) {
            return false;
        }
    }
    return sizeof(gdn_chunks_shared<GDN_CHUNKS_V>) <= ggml_cuda_info().devices[device].smpbo;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

void ggml_cuda_gdn_chunks_launch(
        ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_mma_args<float> & a, const ggml_cuda_gdn_chunks_prologue * pro, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, a, pro, stream);
    GGML_ABORT("not supported");
#else
    constexpr int V  = GDN_CHUNKS_V;
    constexpr int NH = GDN_CHUNKS_NH;

    static const bool half_on = icepick_on("gdn-half");
    if (half_on) {
        const int64_t n_steps = (a.n_tokens + GDN_HALF_C - 1) / GDN_HALF_C;
        ggml_cuda_pool_alloc<gdn_half_qk>   qk(ctx.pool(), n_steps * a.H_k);
        ggml_cuda_pool_alloc<gdn_half_head> heads(ctx.pool(), n_steps * a.H);
        GGML_ASSERT((uintptr_t) qk.get() % 16 == 0 && (uintptr_t) heads.get() % 16 == 0);
        const dim3 grid(a.H_k, n_steps), block(32, 8);
        if (pro) {
            CUDA_SET_SHARED_MEMORY_LIMIT((gdn_half_prepare<NH, true>), sizeof(gdn_half_prepare_shared<NH>));
            gdn_half_prepare<NH, true><<<grid, block, sizeof(gdn_half_prepare_shared<NH>), stream>>>(a, *pro, qk.get(), heads.get());
        } else {
            CUDA_SET_SHARED_MEMORY_LIMIT((gdn_half_prepare<NH, false>), sizeof(gdn_half_prepare_shared<NH>));
            gdn_half_prepare<NH, false><<<grid, block, sizeof(gdn_half_prepare_shared<NH>), stream>>>(a, {}, qk.get(), heads.get());
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_SET_SHARED_MEMORY_LIMIT(gdn_half<V>, sizeof(gdn_half_shared<V>));
        gdn_half<V><<<a.H * (D / V), block, sizeof(gdn_half_shared<V>), stream>>>(a, qk.get(), heads.get());
        CUDA_CHECK(cudaGetLastError());

        static bool logged_half[2] = { false, false };
        if (!logged_half[pro != nullptr]) {
            logged_half[pro != nullptr] = true;
            GGML_LOG_INFO("%s: prompt blocks use the gdn-half kernels%s\n", __func__, pro ? " with the norms and gates of their inputs (gdn-inputs)" : "");
        }
        return;
    }

    const int64_t n_chunks = (a.n_tokens + GDN_CHUNK - 1) / GDN_CHUNK;
    ggml_cuda_pool_alloc<gdn_chunk_qk>   qk(ctx.pool(), n_chunks * a.H_k);
    ggml_cuda_pool_alloc<gdn_chunk_head> heads(ctx.pool(), n_chunks * a.H);
    GGML_ASSERT((uintptr_t) qk.get() % 16 == 0 && (uintptr_t) heads.get() % 16 == 0);

    const dim3 grid_prepare(a.H_k, n_chunks);
    const dim3 block_dims(32, 8);
    if (pro) {
        CUDA_SET_SHARED_MEMORY_LIMIT((gdn_chunks_prepare<NH, true>), sizeof(gdn_prepare_shared<NH>));
        gdn_chunks_prepare<NH, true><<<grid_prepare, block_dims, sizeof(gdn_prepare_shared<NH>), stream>>>(a, *pro, qk.get(), heads.get());
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT((gdn_chunks_prepare<NH, false>), sizeof(gdn_prepare_shared<NH>));
        gdn_chunks_prepare<NH, false><<<grid_prepare, block_dims, sizeof(gdn_prepare_shared<NH>), stream>>>(a, {}, qk.get(), heads.get());
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_SET_SHARED_MEMORY_LIMIT(gdn_chunks<V>, sizeof(gdn_chunks_shared<V>));
    gdn_chunks<V><<<a.H * (D / V), block_dims, sizeof(gdn_chunks_shared<V>), stream>>>(a, qk.get(), heads.get());
    CUDA_CHECK(cudaGetLastError());

    static bool logged[2] = { false, false };
    if (!logged[pro != nullptr]) {
        logged[pro != nullptr] = true;
        GGML_LOG_INFO("%s: prompt blocks use the gdn-chunks kernels%s\n", __func__, pro ? " with the norms and gates of their inputs (gdn-inputs)" : "");
    }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
