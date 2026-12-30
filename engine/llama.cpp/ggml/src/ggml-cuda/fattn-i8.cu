// look-i8: the look back of a prompt block of Muse Glimmer over the whole text on the INT8 tensor cores, which are four times as fast as FP16 ones with FP32 sums.
// Off unless ICEPICK_ON=look-i8, because it rounds in another way: queries, keys and values to 8 bits with one scale per row, the weights to 8 bits against the largest product of
// 128 old words. All sums of a step are exact integers, the totals are FP32. Measured on real text of 25,600 to 131,072 words: 0.5 to 1.2 % off the exact result. (The sums of
// flash_attn_ext_f16 before look-sums: 0.7 to 14 %, with look-sums 0.02 to 0.04 %.)
// The cache stays FP16. Its rows are converted for each block of 1,024 tokens, that is a small part of the time.
// A block of threads works on 8 tokens x 16 heads, all heads that share a head of keys, so that keys and values are loaded once. Its work is a run of steps, over the ends of tiles
// if need be. The parts of a cut tile are put together by the third job. The layers with a window of 2,048 tokens do not come here, they gain nothing.
#include "common-context.cuh"
#include "common-launch.cuh"
#include "fattn-common.cuh"
#include "fattn.cuh"

#include "../ggml-icepick.h"

static constexpr int I8_KEYS   = 128; // old words of a step
static constexpr int I8_D      = 128;
static constexpr int I8_TOKENS = 8;   // one for each warp
static constexpr int I8_HEADS  = 16;
static constexpr int I8_COLS   = I8_TOKENS*I8_HEADS;
static constexpr int I8_PARTS  = 3;   // tiles that a block can touch, see n_pieces
static constexpr int I8_TILE   = I8_KEYS*I8_D;                      // bytes of the keys of a step, the values are as large
static constexpr int I8_SCALES = 3*I8_KEYS*sizeof(float);
static constexpr int I8_MASK   = I8_TOKENS*I8_KEYS*sizeof(half);
static constexpr int I8_STAGE  = 2*I8_TILE + I8_SCALES + I8_MASK;
static constexpr int I8_SHARED = 2*I8_STAGE + 2*sizeof(uint64_t);   // two stages and their barriers
static constexpr float I8_START = 12582912.0f;                      // an integer sum that starts with the bits of this number is the float I8_START + sum, exact below 2^22
static constexpr uint32_t I8_START_BITS = 0x4B400000u;

struct fattn_i8_params {
    const float   * Q;
    const half    * K;
    const half    * V;
    const half    * mask;
    const uint8_t * K8;
    const uint8_t * V8;
    const float   * S;    // for each step: scales of the keys, log2 of the scales of the values, their reciprocals
    float * dst;
    float * part;         // averages of the parts of a cut tile, with the largest score and the sum of the weights
    int64_t s01, s02, s11, s12, s21, s22, s31;
    float scale;
    int   n_tokens;
    int   n_kv_heads;
    int   n_steps;
    int   n_tiles;
    int   n_pieces;
};

extern __shared__ uint4 fattn_i8_shared[];

static __device__ __forceinline__ float fattn_i8_exp2(const float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool A_unsigned>
static __device__ __forceinline__ void fattn_i8_mma(uint32_t * d, const uint32_t * a, const uint32_t b0, const uint32_t b1) {
    if constexpr (A_unsigned) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
static __device__ __forceinline__ void fattn_i8_wait(const uint32_t bar, const int parity) {
    int done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    } while (!done);
}

static __device__ __forceinline__ void fattn_i8_bulk(const uint32_t dst, const void * src, const int n_bytes, const uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n_bytes), "r"(bar) : "memory");
}
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER

// One block for a step and a head of keys, a thread for each row. The order of the bytes is the one in which a warp takes them out of shared memory: 128 bytes at a time, each
// thread the bytes of its fragment.
static __global__ void flash_attn_i8_rows(const fattn_i8_params p, uint8_t * K8, uint8_t * V8, float * S) {
    ggml_cuda_pdl_sync();
    const int     z    = blockIdx.y;
    const int     k    = threadIdx.x;
    const int64_t tile = int64_t(z)*p.n_steps + blockIdx.x;
    const int64_t row  = int64_t(blockIdx.x)*I8_KEYS + k;
    const half * kr = p.K + z*p.s12 + row*p.s11;
    const half * vr = p.V + z*p.s22 + row*p.s21;
    float k_max = 1e-20f;
    float v_max = 1e-20f;
    for (int d = 0; d < I8_D; ++d) {
        k_max = fmaxf(k_max, fabsf(__half2float(kr[d])));
        v_max = fmaxf(v_max, fabsf(__half2float(vr[d])));
    }
    float * s = S + tile*3*I8_KEYS;
    s[0*I8_KEYS + k] = k_max/127.0f;
    s[1*I8_KEYS + k] = log2f(v_max/127.0f);
    s[2*I8_KEYS + k] = 127.0f/v_max;

    uint8_t * kd = K8 + tile*I8_TILE;
    uint8_t * vd = V8 + tile*I8_TILE;
    const int k16  = k % 16;
    const int quad = (k16 % 8)/2;
    const int byte = k16 % 2 + (k16 >= 8 ? 2 : 0);
    for (int d = 0; d < I8_D; ++d) {
        kd[(((k/8*4 + d/32)*2 + (d % 32)/16)*32 + (k % 8)*4 + (d % 16)/4)*4 + d % 4] = (uint8_t) (int8_t) rintf(__half2float(kr[d])*127.0f/k_max);
        vd[((k/16*16 + d/8)*32 + quad*8 + d % 8)*4 + byte]                         = (uint8_t) (int8_t) rintf(__half2float(vr[d])*127.0f/v_max);
    }
}

__launch_bounds__(256, 1)
static __global__ void flash_attn_i8(const fattn_i8_params p) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    const int w    = threadIdx.x / WARP_SIZE; // the token
    const int lane = threadIdx.x % WARP_SIZE;
    const int r    = lane / 4;                // this thread has the heads r and r + 8
    const int pq   = lane % 4;
    const uint32_t shared = ggml_cuda_cvta_generic_to_shared(fattn_i8_shared);
    const uint32_t bars   = shared + 2*I8_STAGE;
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bars + 8*s) : "memory");
        }
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    const int64_t total = int64_t(p.n_tiles)*p.n_steps;
    const int64_t from  = (blockIdx.x + 0)*total/p.n_pieces;
    const int64_t to    = (blockIdx.x + 1)*total/p.n_pieces;

    // one thread starts the copies of a step, the chip does the rest
    int64_t ahead = from;
    const auto load = [&](const int s) {
        if (ahead >= to) {
            return;
        }
        const int tile = ahead / p.n_steps;
        const int step = ahead % p.n_steps;
        const int z    = tile % p.n_kv_heads;
        const int j    = tile / p.n_kv_heads;
        ++ahead;
        const int64_t  at  = int64_t(z)*p.n_steps + step;
        const uint32_t bar = bars + 8*s;
        const uint32_t to_ = shared + s*I8_STAGE;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(I8_STAGE) : "memory");
        fattn_i8_bulk(to_,                        p.K8 + at*I8_TILE,       I8_TILE,   bar);
        fattn_i8_bulk(to_ + I8_TILE,              p.V8 + at*I8_TILE,       I8_TILE,   bar);
        fattn_i8_bulk(to_ + 2*I8_TILE,            p.S  + at*3*I8_KEYS,     I8_SCALES, bar);
        for (int t = 0; t < I8_TOKENS; ++t) {
            fattn_i8_bulk(to_ + 2*I8_TILE + I8_SCALES + t*(I8_MASK/I8_TOKENS), p.mask + min(j*I8_TOKENS + t, p.n_tokens - 1)*p.s31 + int64_t(step)*I8_KEYS, I8_MASK/I8_TOKENS, bar);
        }
    };
    if (threadIdx.x == 0) {
        load(0);
        load(1);
    }

    int stage = 0;
    int round = 0;
    int piece = 0;
    for (int64_t at = from; at < to; ++piece) {
        const int     tile  = at / p.n_steps;
        const int     z     = tile % p.n_kv_heads;
        const int     j     = tile / p.n_kv_heads;
        const int     token = j*I8_TOKENS + w; // behind the last token of the block: computed like the last one, not written
        const int64_t first = int64_t(tile)*p.n_steps;
        const int64_t end   = min(to, first + p.n_steps);
        const bool    whole = at == first && end == first + p.n_steps;

        uint32_t q[4][4];
        float    q_scale[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float * qr = p.Q + (z*I8_HEADS + r + 8*h)*p.s02 + min(token, p.n_tokens - 1)*p.s01;
            float v[32];
            float q_max = 1e-20f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                v[i]  = qr[i/8*32 + (i % 8)/4*16 + pq*4 + i % 4];
                q_max = fmaxf(q_max, fabsf(v[i]));
            }
            q_max = fmaxf(q_max, __shfl_xor_sync(0xFFFFFFFFu, q_max, 1));
            q_max = fmaxf(q_max, __shfl_xor_sync(0xFFFFFFFFu, q_max, 2));
            q_scale[h] = q_max/127.0f*p.scale*1.4426950408889634f; // the scores are powers of 2
            const float inv = 127.0f/q_max;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t x = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    x |= uint32_t(uint8_t(int8_t(__float2int_rn(v[i*4 + b]*inv)))) << 8*b;
                }
                q[i/2][(i % 2)*2 + h] = x;
            }
        }

        float sum[16][4];                      // weights x values: 16 x 2 values of two heads
        float s_max [2] = { -1e30f, -1e30f };  // largest score so far, the weights are measured against it
        float weight[2] = { 0.0f, 0.0f };      // sum of the weights
#pragma unroll
        for (int t = 0; t < 16; ++t) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum[t][i] = 0.0f;
            }
        }

#pragma unroll 1
        for (; at < end; ++at) {
            fattn_i8_wait(bars + 8*stage, round & 1);
            const uint32_t * K = (const uint32_t *) ((const char *) fattn_i8_shared + stage*I8_STAGE);
            const uint32_t * V = K + I8_TILE/sizeof(uint32_t);
            const float    * S = (const float *) (V + I8_TILE/sizeof(uint32_t));
            const half     * M = (const half  *) (S + 3*I8_KEYS) + w*I8_KEYS;

            uint32_t c[16][4];
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c[t][i] = I8_START_BITS;
                }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const uint32_t * k = K + (t*4 + b)*64 + r*4 + pq;
                    fattn_i8_mma<false>(c[t], q[b], k[0], k[32]);
                }
            }

            // log2 of weight x scale of the value's row
            float f[16][4];
            float t_max[2] = { -1e30f, -1e30f };
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int   key     = t*8 + pq*2 + e;
                    const float k_scale = S[key];
                    const float add     = S[I8_KEYS + key] + __half2float(M[key]);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        f[t][h*2 + e] = fmaf(__uint_as_float(c[t][h*2 + e]) - I8_START, q_scale[h]*k_scale, add);
                        t_max[h]      = fmaxf(t_max[h], f[t][h*2 + e]);
                    }
                }
            }
            float old [2];
            float step[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                t_max[h] = fmaxf(t_max[h], __shfl_xor_sync(0xFFFFFFFFu, t_max[h], 1));
                t_max[h] = fmaxf(t_max[h], __shfl_xor_sync(0xFFFFFFFFu, t_max[h], 2));
                const float s_new = fmaxf(s_max[h], t_max[h]);
                old [h]  = fattn_i8_exp2(s_max[h] - s_new);
                step[h]  = fattn_i8_exp2(t_max[h] - s_new)*(1.0f/255.0f);
                s_max[h] = s_new;
            }

            uint32_t a[4][4];
            float    add[2] = { 0.0f, 0.0f };
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h = i % 2;
                    uint32_t n[4];
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int   t = g*4 + (i/2)*2 + b/2;
                        const float x = fmaf(fattn_i8_exp2(f[t][h*2 + b % 2] - t_max[h]), 255.0f, I8_START);
                        n[b]   = __float_as_uint(x);
                        add[h] = fmaf(x - I8_START, S[2*I8_KEYS + t*8 + pq*2 + b % 2], add[h]); // the rounded weight, so that all weights together stay 1
                    }
                    a[g][i] = __byte_perm(__byte_perm(n[0], n[1], 0x0040), __byte_perm(n[2], n[3], 0x0040), 0x5410);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                weight[h] = fmaf(weight[h], old[h], add[h]*step[h]);
            }

#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    c[t][i] = I8_START_BITS;
                }
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    const uint32_t * v = V + (g*32 + t)*32 + pq*8 + r;
                    fattn_i8_mma<true>(c[t], a[g], v[0], v[512]);
                }
            }
#pragma unroll
            for (int t = 0; t < 16; ++t) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[t][i] = fmaf(__uint_as_float(c[t][i]) - I8_START, step[i/2], sum[t][i]*old[i/2]);
                }
            }

            __syncthreads();
            if (threadIdx.x == 0) {
                load(stage);
            }
            round += stage;
            stage ^= 1;
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            weight[h] += __shfl_xor_sync(0xFFFFFFFFu, weight[h], 1);
            weight[h] += __shfl_xor_sync(0xFFFFFFFFu, weight[h], 2);
        }
        if (whole && token >= p.n_tokens) {
            continue;
        }
        const int row = whole ? I8_D : I8_D + 2;
        float * dst = whole ? p.dst + (int64_t(token)*p.n_kv_heads + z)*I8_HEADS*I8_D : p.part + ((int64_t(blockIdx.x)*I8_PARTS + piece)*I8_COLS + w*I8_HEADS)*row;
        const float inv[2] = { 1.0f/weight[0], 1.0f/weight[1] };
#pragma unroll
        for (int t = 0; t < 16; ++t) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[(r + i/2*8)*row + t*8 + pq*2 + i % 2] = sum[t][i]*inv[i/2];
            }
        }
        if (!whole && pq < 2) {
            dst[(r + 0)*row + I8_D + pq] = pq ? weight[0] : s_max[0];
            dst[(r + 8)*row + I8_D + pq] = pq ? weight[1] : s_max[1];
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

// One block for each tile. The parts of a cut tile are averages with the weight sum*2^max. A part without a visible word has the weight 0
static __global__ void flash_attn_i8_join(const fattn_i8_params p) {
    ggml_cuda_pdl_sync();
    const int     tile  = blockIdx.x;
    const int     z     = tile % p.n_kv_heads;
    const int     c     = threadIdx.x % I8_COLS;
    const int     side  = threadIdx.x / I8_COLS;
    const int     token = tile/p.n_kv_heads*I8_TOKENS + c/I8_HEADS;
    const int64_t total = int64_t(p.n_tiles)*p.n_steps;
    const int64_t first = int64_t(tile)*p.n_steps;
    const int64_t end   = first + p.n_steps;
    if (token >= p.n_tokens) {
        return;
    }

    constexpr int max_parts = 16; // see n_pieces
    const float * part[max_parts];
    int n = 0;
    for (int b = ((first + 1)*p.n_pieces - 1)/total; b < p.n_pieces && n < max_parts; ++b) {
        const int64_t b_from = b*total/p.n_pieces;
        const int64_t b_to   = (b + 1)*total/p.n_pieces;
        if (b_from >= end) {
            break;
        }
        if (b_from <= first && b_to >= end) {
            return; // one block had the whole tile and has written the result
        }
        part[n++] = p.part + ((int64_t(b)*I8_PARTS + tile - b_from/p.n_steps)*I8_COLS + c)*(I8_D + 2);
    }
    float s_max = -1e30f;
    for (int i = 0; i < n; ++i) {
        s_max = fmaxf(s_max, part[i][I8_D]);
    }
    float weight[max_parts];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        weight[i] = fattn_i8_exp2(part[i][I8_D] - s_max)*part[i][I8_D + 1];
        sum      += weight[i];
    }
    float * dst = p.dst + ((int64_t(token)*p.n_kv_heads + z)*I8_HEADS + c % I8_HEADS)*I8_D;
    for (int d = side*I8_D/2; d < (side + 1)*I8_D/2; ++d) {
        float x = 0.0f;
        for (int i = 0; i < n; ++i) {
            x += weight[i] > 0.0f ? weight[i]/sum*part[i][d] : 0.0f;
        }
        dst[d] = x;
    }
}

bool ggml_cuda_flash_attn_ext_i8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool on = icepick_on("look-i8");
    if (!on) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int device = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_BLACKWELL || !mask || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7]) {
        return false;
    }
    const int64_t n_tokens = Q->ne[1];
    const int64_t n_cells  = K->ne[1];
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 || Q->ne[0] != I8_D || K->ne[0] != I8_D ||
            V->ne[0] != I8_D || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[2] != I8_HEADS*K->ne[2] || V->ne[2] != K->ne[2] || V->ne[1] != n_cells || n_tokens < 256 || n_cells <= 4096 ||
            n_cells % I8_KEYS != 0 || mask->ne[0] != n_cells || mask->ne[1] < n_tokens || mask->ne[2] != 1 || mask->ne[3] != 1 || !ggml_cuda_is_aligned(mask, 16) || !ggml_is_contiguous(dst) ||
            ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }

    fattn_i8_params p = {};
    p.Q          = (const float *) Q->data;
    p.K          = (const half  *) K->data;
    p.V          = (const half  *) V->data;
    p.mask       = (const half  *) mask->data;
    p.dst        = (float       *) dst->data;
    p.s01        = Q->nb[1]/sizeof(float);
    p.s02        = Q->nb[2]/sizeof(float);
    p.s11        = K->nb[1]/sizeof(half);
    p.s12        = K->nb[2]/sizeof(half);
    p.s21        = V->nb[1]/sizeof(half);
    p.s22        = V->nb[2]/sizeof(half);
    p.s31        = mask->nb[1]/sizeof(half);
    p.scale      = ggml_get_op_params_f32(dst, 0);
    p.n_tokens   = n_tokens;
    p.n_kv_heads = K->ne[2];
    p.n_steps    = n_cells/I8_KEYS;
    p.n_tiles    = (n_tokens + I8_TOKENS - 1)/I8_TOKENS*K->ne[2];
    p.n_pieces   = ggml_cuda_info().devices[device].nsm; // one block for each SM

    // a block may touch I8_PARTS tiles and a tile may be cut into 16 parts: true for 64 to 340 tiles on 170 SMs
    if (p.n_tiles*8 < p.n_pieces || p.n_tiles > 2*p.n_pieces) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const size_t n = size_t(p.n_steps)*p.n_kv_heads;
    ggml_cuda_pool_alloc<uint8_t> K8  (ctx.pool(), n*I8_TILE);
    ggml_cuda_pool_alloc<uint8_t> V8  (ctx.pool(), n*I8_TILE);
    ggml_cuda_pool_alloc<float>   S   (ctx.pool(), n*3*I8_KEYS);
    ggml_cuda_pool_alloc<float>   part(ctx.pool(), size_t(p.n_pieces)*I8_PARTS*I8_COLS*(I8_D + 2));
    p.K8   = K8.get();
    p.V8   = V8.get();
    p.S    = S.get();
    p.part = part.get();

    static bool raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!raised[device]) {
        CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void *>(flash_attn_i8), cudaFuncAttributeMaxDynamicSharedMemorySize, I8_SHARED));
        raised[device] = true;
        GGML_LOG_INFO("icepick: look-i8: the look back of prompt blocks over the whole text runs in INT8\n");
    }
    ggml_cuda_kernel_launch(flash_attn_i8_rows, ggml_cuda_kernel_launch_params(dim3(p.n_steps, p.n_kv_heads), dim3(I8_KEYS), 0, stream), p, K8.get(), V8.get(), S.get());
    ggml_cuda_kernel_launch(flash_attn_i8,      ggml_cuda_kernel_launch_params(dim3(p.n_pieces), dim3(256), I8_SHARED, stream), p);
    ggml_cuda_kernel_launch(flash_attn_i8_join, ggml_cuda_kernel_launch_params(dim3(p.n_tiles),  dim3(256), 0,         stream), p);
    return true;
}
