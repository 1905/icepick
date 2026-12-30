#pragma once

// experts-flow: mul_mat_q_experts for Q4_K with the same tiles and sums, but less work around the products. Q5_K and Q6_K were 2 to 15 % slower this
// way on the RTX 5090: their high bits need too many registers.
// Two blocks per SM. A step has 256 values of k. mul_mat_q loads the weights of a step, waits, stores them, multiplies the first half with
// the columns, loads the other columns, waits, multiplies. Here (generated code of mul_mat_q_experts<Q4_K, 32, true>: of 1,254 instructions
// per step and warp 420 unpack weights, and nothing is loaded while a block multiplies):
// - the weights and the columns of the next step are on their way into registers while this step is multiplied,
// - 16 bytes per load and store and not 4, addresses go on by additions,
// - all columns of a step are in shared memory at once: two barriers per step and not four, one wait for L2 less,
// - only the weights of 32 values of k are in registers, so the loads have room below the limit of 128 registers.

#include "mmq.cuh"
#include "mmq-flow-kernel.cuh"

static constexpr int MMQ_EXPERTS_FLOW_STRIDE = 76; // ints per row of weights: 64 for 256 values, 8 for the scales, 4 against bank conflicts

static constexpr __host__ __device__ int mmq_experts_flow_nbytes_shared(const int J) {
    return sizeof(int)*(J + 2*J*MMQ_TILE_Y_K + 128*MMQ_EXPERTS_FLOW_STRIDE);
}

template <int J, bool has_fusion>
__launch_bounds__(ggml_cuda_mmq_get_nthreads(GGML_TYPE_Q4_K, J, false, GGML_PREC_Q8), 2)
static __global__ void mul_mat_q_experts_flow(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y, const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, void * __restrict__ dst, const ggml_glu_op glu_op, const float glu_limit,
        const int blocks_per_ne00, const int nrows_x, const int stride_row_x, const int ncols_y, const int stride_col_dst,
        const int stride_channel_x, const ggml_type type_dst, const bool prefetch) {
#ifdef TURING_MMA_AVAILABLE
    constexpr ggml_type type = GGML_TYPE_Q4_K;
    typedef tile<16, 8, int> tile_A;
    typedef tile< 8, 8, int> tile_B;
    typedef tile<16, 8, int> tile_C;

    constexpr int nwarps        = ggml_cuda_mmq_get_nthreads(type, J, false, GGML_PREC_Q8)/WARP_SIZE;
    constexpr int I             = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8);
    constexpr int I_dst         = has_fusion ? I/2 : I;
    constexpr int rows_per_warp = ggml_cuda_mmq_get_rows_per_warp(type, J, false, GGML_PREC_Q8);
    constexpr int ntx           = rows_per_warp/tile_C::I;
    constexpr int NJ            = J/(ntx*tile_C::J);
    constexpr int bs            = ggml_cuda_type_traits<type>::bs;
    constexpr int stride        = MMQ_EXPERTS_FLOW_STRIDE;
    constexpr int n_rows4       = 4;                  // groups of 4 rows whose weights a warp loads
    constexpr int n_y           = 2*J*MMQ_TILE_Y_K/4; // pieces of 16 bytes of the columns of a step
    constexpr int n_y_thread    = (n_y + 255)/256;
    static_assert(I == 128 && nwarps == 8 && bs == 144, "bad tile");

    const ggml_cuda_mm_id_tile_spec ts = tile_spec[blockIdx.x];
    const int it = blockIdx.y;
    if (ts.col_low == ts.col_high) {
        return;
    }

    extern __shared__ int data_mul_mat_q[];
    int   * ids   = data_mul_mat_q;
    int   * s_y   = data_mul_mat_q + J; // J is a multiple of 8, but only 16 bytes aligned with a multiple of 4
    int   * s_x   = s_y + 2*J*MMQ_TILE_Y_K;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp*WARP_SIZE + lane;
    if (tid < J) {
        ids[tid] = ids_dst[ts.col_low + tid];
    }

    // As ggml_cuda_mmq_x_row: a fused tile has 8 rows of up, 8 rows of gate and so on
    static_assert(!has_fusion || GGML_CUDA_MMQ_FUSION_ROWS == 8, "bad order of the rows");
    const int64_t row_bytes = int64_t(stride_row_x)*bs;
    const auto row_ptr = [&](const int i) {
        const char * base = has_fusion && (i/8) % 2 != 0 ? x_gate : x;
        const int row = has_fusion ? (i/16)*8 + i % 8 : i;
        return base + int64_t(ts.expert)*stride_channel_x*bs + (int64_t(it)*I_dst + row)*row_bytes;
    };
    const int     lane8 = lane % 8;
    const int     i_q   = 4*warp + lane/8; // 8 lanes for the 4 bit part of a row, then the row 32 further
    const int64_t next4 = (has_fusion ? 16 : 32)*row_bytes;
    const char *  p_q   = row_ptr(i_q) + 16 + 16*lane8;
    const int     i_h   = 16*warp + lane/2; // 2 lanes for the scales of a row
    const char *  p_h   = row_ptr(i_h);
    const char *  p_y   = (const char *) (y + ts.col_low*MMQ_TILE_Y_K);
    const int64_t half_y = int64_t(ncols_y)*sizeof(block_q8_1_mmq);
    int off_y[n_y_thread];
#pragma unroll
    for (int m = 0; m < n_y_thread; ++m) {
        off_y[m] = 16*((m*256 + tid) % (n_y/2)); // the second half of the pieces is one stage of ncols_y columns further
    }

    // what a step loads
    struct step_t {
        int4 q[n_rows4];
        int4 h;
        int4 y[n_y_thread];
    };
    const auto load = [&](step_t & s) {
        const char * p = p_q;
#pragma unroll
        for (int n = 0; n < n_rows4; ++n) {
            s.q[n] = *(const int4 *) p;
            p += next4;
        }
        s.h = *(const int4 *) p_h;
#pragma unroll
        for (int m = 0; m < n_y_thread; ++m) {
            const int l = m*256 + tid;
            if (l < n_y) {
                s.y[m] = *(const int4 *) (p_y + (l < n_y/2 ? 0 : half_y) + off_y[m]);
            }
        }
        p_q += bs;
        p_h += bs;
        p_y += 2*half_y;
    };
    // the bits as in ggml_cuda_mmq_load_tiles_q4_K
    const auto store = [&](const step_t & s) {
        int * d = s_x + i_q*stride + 16*(lane8/2) + 4*(lane8 % 2);
#pragma unroll
        for (int n = 0; n < n_rows4; ++n) {
            const int4 q  = s.q[n];
            const int4 lo = make_int4( q.x       & 0x0F0F0F0F,  q.y       & 0x0F0F0F0F,  q.z       & 0x0F0F0F0F,  q.w       & 0x0F0F0F0F);
            const int4 hi = make_int4((q.x >> 4) & 0x0F0F0F0F, (q.y >> 4) & 0x0F0F0F0F, (q.z >> 4) & 0x0F0F0F0F, (q.w >> 4) & 0x0F0F0F0F);
            *(int4 *) (d + n*32*stride + 0) = lo;
            *(int4 *) (d + n*32*stride + 8) = hi;
        }
        {
            const int scales[3] = { s.h.y, s.h.z, s.h.w };
            const bool second = lane % 2 != 0;
            const int sc32 = second ? unpack_scales_q45_K(scales, 1) : unpack_scales_q45_K(scales, 0);
            const int  m32 = second ? unpack_scales_q45_K(scales, 3) : unpack_scales_q45_K(scales, 2);
            const uint8_t * sc8 = (const uint8_t *) &sc32;
            const uint8_t *  m8 = (const uint8_t *)  &m32;
            const int  dm_bits  = s.h.x;
            const half2 dm = *(const half2 *) &dm_bits * make_half2(1.0f, -1.0f);
            half2 out[4];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                out[l] = dm*make_half2(sc8[l], m8[l]);
            }
            *(int4 *) (s_x + i_h*stride + 2*MMQ_TILE_NE_K + 4*(lane % 2)) = *(const int4 *) out;
        }
#pragma unroll
        for (int m = 0; m < n_y_thread; ++m) {
            const int l = m*256 + tid;
            if (l < n_y) {
                ((int4 *) s_y)[l] = s.y[m];
            }
        }
    };

    const int i0   = (warp/ntx)*rows_per_warp;
    const int j_y  = (warp%ntx)*tile_C::J*MMQ_TILE_Y_K;
    const int bias = (int) __float_as_uint(MMQ_FLOW_BIAS);

    float sum[I*J/(nwarps*WARP_SIZE)] = {0.0f};

    step_t s;
    load(s);
    for (int step = 0; step < blocks_per_ne00; ++step) {
        store(s);
        __syncthreads();
        if (step + 1 < blocks_per_ne00) {
            load(s);
            if (prefetch && step + 2 < blocks_per_ne00) {
                // the first and the last cache line of a row, p_h already is at the step behind the next one
                ggml_cuda_prefetch_l2(p_h + (lane % 2)*(bs - 1));
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) { // 32 values each, the first 4 with the first half of the columns
            const int * x_k = s_x + i0*stride + 8*k;
            tile_A A [ntx];
            float2 dm[ntx][2];
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                load_ldmatrix(A[n], x_k + n*tile_A::I*stride, stride);
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    dm[n][l] = __half22float2(((const half2 *) s_x)[(i0 + n*tile_A::I + tile_C::get_i(2*l))*stride + 2*MMQ_TILE_NE_K + k]);
                }
            }
            const int * y_k = s_y + (k/4)*J*MMQ_TILE_Y_K + j_y;
#pragma unroll
            for (int jn = 0; jn < NJ; ++jn) {
                const int * y_j = y_k + jn*ntx*tile_C::J*MMQ_TILE_Y_K;
                tile_B B;
                float2 ds[2];
                load_generic(B, y_j + 4 + 8*(k % 4), MMQ_TILE_Y_K);
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    ds[l] = __half22float2(((const half2 *) y_j)[tile_C::get_j(l)*MMQ_TILE_Y_K + k % 4]);
                }
#pragma unroll
                for (int n = 0; n < ntx; ++n) {
                    tile_C C;
                    mmq_flow_mma(C, A[n], B, bias);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        // as in ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma. The difference is exact: it is the sum of the products as a float
                        float & v = sum[(jn*ntx + n)*tile_C::ne + l];
                        v += dm[n][l/2].x*ds[l%2].x*__fadd_rn(mmq_flow_as_float(C.x[l]), -MMQ_FLOW_BIAS);
                        v += dm[n][l/2].y*ds[l%2].y;
                    }
                }
            }
        }
        __syncthreads();
    }

    const int64_t offset_dst = int64_t(it)*I_dst;
    const int     i_max      = nrows_x - it*I_dst - 1;
    const int     j_sup      = ts.col_high - ts.col_low;
    if (type_dst == GGML_TYPE_F32) {
        ggml_cuda_mmq_write_back<type, J, false, GGML_PREC_Q8, has_fusion, GGML_TYPE_F32>(
            sum, ids, (float *) dst + offset_dst, nullptr, stride_col_dst, i_max, j_sup, glu_op, glu_limit, nullptr, nullptr);
    } else {
        ggml_cuda_mmq_write_back<type, J, false, GGML_PREC_Q8, has_fusion, GGML_TYPE_BF16>(
            sum, ids, (nv_bfloat16 *) dst + offset_dst, nullptr, stride_col_dst, i_max, j_sup, glu_op, glu_limit, nullptr, nullptr);
    }
#else
    GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, glu_op, glu_limit, blocks_per_ne00, nrows_x, stride_row_x, ncols_y, stride_col_dst, stride_channel_x, type_dst, prefetch);
    NO_DEVICE_CODE;
#endif // TURING_MMA_AVAILABLE
}
