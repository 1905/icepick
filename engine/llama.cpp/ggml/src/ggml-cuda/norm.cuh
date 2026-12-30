#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

// whether the kernel of ggml_cuda_op_rms_norm_mul_sigmoid can take these nodes
bool ggml_cuda_rms_norm_mul_sigmoid_supported(const ggml_tensor * dst, const ggml_tensor * mul_tensor, const ggml_tensor * gate, const ggml_tensor * out);

// out = rms_norm(x)*w * sigmoid(gate): dst is the RMS_NORM, mul_tensor the MUL by the weight, out the MUL by the SIGMOID of gate
void ggml_cuda_op_rms_norm_mul_sigmoid(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const ggml_tensor * mul_tensor, const ggml_tensor * gate, ggml_tensor * out);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

// norm-pair: sum = rms_norm(x)*w1 + residual, then out = rms_norm(sum)*w2, the end of one block of a layer and the start of the next.
// The rows that ggml_cuda_op_rms_norm_pair takes, all in one job. ICEPICK_OFF=norm-pair
struct ggml_cuda_rms_norm_pair {
    const ggml_tensor * x, * w1, * residual, * w2;
    ggml_tensor * sum, * out;
    float eps1, eps2;
};
bool ggml_cuda_rms_norm_pair_supported(const ggml_cuda_rms_norm_pair & p);
void ggml_cuda_op_rms_norm_pair(ggml_backend_cuda_context & ctx, const ggml_cuda_rms_norm_pair & p);
bool ggml_cuda_try_rms_norm_few(ggml_backend_cuda_context & ctx, const ggml_cuda_rms_norm_pair & p);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);
