#include "mmq-fp4-flow.cuh"
#include "mmq-fp4-flow-kernel.cuh"
#include "../ggml-icepick.h"

#include <cuda.h>

#include <algorithm>

static_assert(sizeof(fp4f_map) == sizeof(CUtensorMap), "a map is the descriptor of the tensor copy unit");

typedef CUresult (*fp4f_encode_t)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *, const cuuint32_t *,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html, so nothing has to be linked
static fp4f_encode_t fp4f_encode() {
    static const fp4f_encode_t fn = []() {
        void * f = nullptr;
        cudaDriverEntryPointQueryResult status;
        const cudaError_t err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &status);
        return err == cudaSuccess && status == cudaDriverEntryPointSuccess ? (fp4f_encode_t) f : nullptr;
    }();
    return fn;
}

// rows of an NVFP4 matrix as bytes, copied in boxes of box_rows pieces of FP4F_SR bytes
static bool fp4f_make_map(fp4f_map & map, const char * w, const int64_t row_bytes, const int64_t nrows, const int box_rows) {
    const cuuint64_t dims[2]    = { (cuuint64_t) row_bytes, (cuuint64_t) nrows };
    const cuuint64_t strides[1] = { (cuuint64_t) row_bytes };
    const cuuint32_t box[2]     = { FP4F_SR, (cuuint32_t) box_rows };
    const cuuint32_t ones[2]    = { 1, 1 };
    return fp4f_encode()((CUtensorMap *) &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *) w, dims, strides, box, ones, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool ggml_cuda_mul_mat_q_fp4_flow(ggml_backend_cuda_context & ctx, const mmq_args & a, cudaStream_t stream) {
    static const bool on = icepick_on("fp4-flow");
    const auto &  dev       = ggml_cuda_info().devices[ctx.device];
    const bool    glu       = a.fusion.gate != nullptr;
    const int     tile_rows = glu ? FP4F_I/2 : FP4F_I;
    const int64_t row_bytes = a.stride_row_x*(int64_t) sizeof(block_nvfp4);
    if (!on || dev.cc != GGML_CUDA_CC_BLACKWELL || a.type_x != GGML_TYPE_NVFP4 || a.y_scale == nullptr || a.type_dst != GGML_TYPE_F32 || a.ids_dst != nullptr || a.J_best != FP4F_J ||
            a.nchannels_x != 1 || a.nchannels_y != 1 || a.nsamples_x != 1 || a.nsamples_y != 1 || a.ncols_y != a.ncols_dst || a.ncols_dst < 256 || a.ncols_dst > 8192 ||
            a.ncols_x % (FP4F_K*FP4F_KO) != 0 || a.ncols_x >= (1 << 17) || a.nrows_x % tile_rows != 0 || a.nrows_x >= (1 << 20) || a.nrows_dst % 4 != 0 || row_bytes % 16 != 0 ||
            (uintptr_t) a.x % 16 != 0 || (uintptr_t) a.y % 16 != 0 || (uintptr_t) a.dst % 16 != 0 ||
            (glu && ((uintptr_t) a.fusion.gate % 16 != 0 || a.fusion.glu_op != GGML_GLU_OP_SWIGLU)) || fp4f_encode() == nullptr) {
        return false;
    }
    fp4f_params p = {};
    if (!fp4f_make_map(p.map[0], a.x, row_bytes, a.nrows_x, tile_rows) || (glu && !fp4f_make_map(p.map_gate, (const char *) a.fusion.gate, row_bytes, a.nrows_x, tile_rows))) {
        return false;
    }
    p.w[0]       = a.x;
    p.w_gate     = (const char *) a.fusion.gate;
    p.scale[0]   = (const float *) a.fusion.x_scale;
    p.scale_gate = (const float *) a.fusion.gate_scale;
    p.dst[0]     = (float *) a.dst;
    p.stride[0]  = (int) a.nrows_dst;
    for (int k = 0; k < FP4F_NSEG; ++k) {
        p.end[k] = (int) (a.nrows_x/tile_rows);
    }
    p.y         = (const char *) a.y;
    p.y_scale   = a.y_scale;
    p.row_bytes = row_bytes;
    p.nstages   = (int) (a.ncols_x/FP4F_K);
    p.ncols     = (int) a.ncols_dst;
    p.ntj       = (p.ncols + FP4F_J - 1)/FP4F_J;
    p.nteams    = (int) std::min<int64_t>(std::max(1, dev.nsm/p.ntj), int64_t(p.end[0])*(p.nstages/FP4F_KO));
    const int nblocks = p.nteams*p.ntj;

    ggml_cuda_pool_alloc<float> part(ctx.pool(), size_t(nblocks)*FP4F_I*FP4F_J);
    ggml_cuda_pool_alloc<int>   flag(ctx.pool(), size_t(nblocks)*FP4F_NW);
    p.part = part.get();
    p.flag = flag.get();
    CUDA_CHECK(cudaMemsetAsync(p.flag, 0, size_t(nblocks)*FP4F_NW*sizeof(int), stream));
    const ggml_cuda_kernel_launch_params launch(dim3(nblocks), dim3(FP4F_NW*32), FP4F_NBYTES_SHARED, stream);
    if (glu) {
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_fp4_flow<true>, FP4F_NBYTES_SHARED); // once per kernel, so not in a function for both
        ggml_cuda_kernel_launch(mul_mat_fp4_flow<true>, launch, p);
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_fp4_flow<false>, FP4F_NBYTES_SHARED);
        ggml_cuda_kernel_launch(mul_mat_fp4_flow<false>, launch, p);
    }

    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("icepick: fp4-flow: prompt blocks times NVFP4 weights with 4-bit inputs\n");
    }
    return true;
}
