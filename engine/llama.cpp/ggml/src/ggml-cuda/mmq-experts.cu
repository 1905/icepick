#include "mmq-experts.cuh"
#include "mmq-experts-kernel.cuh"
#include "mmq-experts-flow-kernel.cuh"
#include "icepick-cards.cuh"
#include "../ggml-icepick.h"

#include <algorithm>

template <ggml_type type, int J, bool has_fusion>
static bool launch_mul_mat_q_experts(const mmq_args & args, const ggml_cuda_mmq_config & config, const int cc, cudaStream_t stream) {
    static const bool prefetch = !icepick_off("expert-prefetch"); // changes no value
    const int    I_dst         = has_fusion ? config.I/2 : config.I;
    const int    nti           = (args.nrows_x + I_dst - 1)/I_dst;
    const size_t nbytes_shared = mmq_get_nbytes_shared(config, cc);
    const dim3   block_dims(WARP_SIZE, config.nthreads/WARP_SIZE, 1);

    // experts-flow: see mmq-experts-flow-kernel.cuh. Switch it off with ICEPICK_OFF=experts-flow
    if constexpr (type == GGML_TYPE_Q4_K) {
        static const bool flow = !icepick_off("experts-flow");
        // gate and up 316 -> 286 us on the RTX 5090
        if (flow && config.I == 128 && config.nthreads == 256 && ggml_cuda_fits_smem(mmq_experts_flow_nbytes_shared(J)) && (uintptr_t) args.x % 16 == 0 && (uintptr_t) args.fusion.gate % 16 == 0 && (uintptr_t) args.y % 16 == 0) {
            const size_t nbytes = mmq_experts_flow_nbytes_shared(J);
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_experts_flow<J, has_fusion>), nbytes);
            mul_mat_q_experts_flow<J, has_fusion><<<dim3(args.ntj, nti, 1), block_dims, nbytes, stream>>>(
                args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, args.fusion.glu_op, args.fusion.glu_limit,
                (int) (args.ncols_x/ggml_cuda_type_traits<type>::qk), (int) args.nrows_x, (int) args.stride_row_x, (int) args.ncols_y, (int) args.nrows_dst,
                (int) args.stride_channel_x, args.type_dst, prefetch);
            CUDA_CHECK(cudaGetLastError());
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("icepick: prompt blocks use the experts-flow kernel\n");
            }
            return true;
        }
    }

    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_experts<type, J, has_fusion>), nbytes_shared);
    const auto launch = [&](auto... p) {
        const auto kernel = mul_mat_q_experts<type, J, has_fusion>;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        // Not measured, so it is off: the 150 to 300 MB of weights that a job reads go through L2 and push out the residual and the results
        // of the experts, which the next jobs read again from video memory. Lines with the streaming property are evicted first:
        // https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
        static const bool stream_weights = icepick_on("stream-weights");
        if (stream_weights) {
            static const size_t max_window = [] {
                cudaDeviceProp prop;
                CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_device()));
                GGML_LOG_INFO("icepick: stream-weights: the largest window is %d bytes\n", prop.accessPolicyMaxWindowSize);
                return prop.accessPolicyMaxWindowSize > 0 ? (size_t) prop.accessPolicyMaxWindowSize - 1 : 0;
            }();
            const size_t nbytes = args.nchannels_x*args.stride_channel_x*ggml_cuda_type_traits<type>::bs;
            const char * gate   = has_fusion ? (const char *) args.fusion.gate : args.x;
            const char * begin  = std::min(args.x, gate);
            const char * end    = std::max(args.x, gate) + nbytes;
            // between the two matrices are other weights, or they are too far apart: then only one of them
            if ((size_t) (end - begin) > max_window) {
                begin = args.x;
                end   = args.x + std::min(nbytes, max_window);
            }
            if (end > begin) {
                cudaLaunchAttribute attr = {};
                attr.id = cudaLaunchAttributeAccessPolicyWindow;
                attr.val.accessPolicyWindow = { const_cast<char *>(begin), (size_t) (end - begin), 1.0f, cudaAccessPropertyStreaming, cudaAccessPropertyNormal };
                cudaLaunchConfig_t cfg = {};
                cfg.gridDim          = dim3(args.ntj, nti, 1);
                cfg.blockDim         = block_dims;
                cfg.dynamicSmemBytes = nbytes_shared;
                cfg.stream           = stream;
                cfg.attrs            = &attr;
                cfg.numAttrs         = 1;
                CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p...));
                return;
            }
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        kernel<<<dim3(args.ntj, nti, 1), block_dims, nbytes_shared, stream>>>(p...);
    };
    launch(
        args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, args.fusion.glu_op, args.fusion.glu_limit,
        (int) (args.ncols_x/ggml_cuda_type_traits<type>::qk), (int) args.nrows_x, (int) args.stride_row_x, (int) args.ncols_y, (int) args.nrows_dst,
        (int) args.stride_channel_x, args.type_dst, prefetch);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <ggml_type type, bool has_fusion>
static bool launch_mul_mat_q_experts_J(const mmq_args & args, const ggml_cuda_mmq_config & config, const int cc, cudaStream_t stream) {
    switch (args.J_best) {
        case 16: return launch_mul_mat_q_experts<type, 16, has_fusion>(args, config, cc, stream);
        case 24: return launch_mul_mat_q_experts<type, 24, has_fusion>(args, config, cc, stream);
        case 32: return launch_mul_mat_q_experts<type, 32, has_fusion>(args, config, cc, stream);
        default: return false;
    }
}

bool ggml_cuda_mul_mat_q_experts(const mmq_args & args, cudaStream_t stream) {
    static const bool off = icepick_off("expert-pairs");

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    const int nsm    = ggml_cuda_info().devices[device].nsm;

    // tuned for prompt blocks on Blackwell
    if (off || !ggml_cuda_icepick_card(cc) || args.ids_dst == nullptr || args.ncols_dst < 8*256 /* 256 tokens, 8 experts each */ || args.y_scale != nullptr || args.nchannels_y != 1 ||
            args.nsamples_x != 1 || args.nsamples_y != 1 || ggml_cuda_mmq_needs_fallback(args.nrows_x)) {
        return false;
    }
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(args.type_x, args.J_best, false, cc, GGML_PREC_Q8);

    const bool    has_fusion = args.fusion.gate != nullptr;
    const int     I_dst      = has_fusion ? config.I/2 : config.I;
    const int64_t nti        = (args.nrows_x + I_dst - 1)/I_dst;
    const int64_t ntiles     = nti*args.ntj;
    if (config.type == GGML_TYPE_COUNT || nti > 65535 || args.ncols_x % config.K_vram != 0) {
        return false;
    }
    // Without fusion mul_mat_q splits k of some tiles in small products, then the sums have another order. As in launch_mul_mat_q_impl.
    const int64_t nwaves = (ntiles + nsm - 1)/nsm;
    if (!has_fusion && 100*ntiles/(nsm*nwaves) < 90 && !ggml_cuda_mm_ids_tiles_by_col(args.nchannels_x, args.ncols_dst, args.J_best)) {
        return false;
    }

    bool done = false;
    switch (args.type_x) {
        // a block of 1,024 tokens on an RTX 5090, us before and after: gate + up Q4_K 335 -> 322, Q5_K 373 -> 354, down Q6_K 277 -> 239,
        // Q5_K 240 -> 213
        case GGML_TYPE_Q4_K:
            done = has_fusion ? launch_mul_mat_q_experts_J<GGML_TYPE_Q4_K, true>(args, config, cc, stream) : launch_mul_mat_q_experts_J<GGML_TYPE_Q4_K, false>(args, config, cc, stream);
            break;
        case GGML_TYPE_Q5_K:
            done = has_fusion ? launch_mul_mat_q_experts_J<GGML_TYPE_Q5_K, true>(args, config, cc, stream) : launch_mul_mat_q_experts_J<GGML_TYPE_Q5_K, false>(args, config, cc, stream);
            break;
        case GGML_TYPE_Q6_K:
            done = !has_fusion && launch_mul_mat_q_experts_J<GGML_TYPE_Q6_K, false>(args, config, cc, stream);
            break;
        default:
            break;
    }

    static bool logged = false;
    if (done && !logged) {
        logged = true;
        GGML_LOG_INFO("%s: prompt blocks use the expert-pairs kernel\n", __func__);
    }
    return done;
}
