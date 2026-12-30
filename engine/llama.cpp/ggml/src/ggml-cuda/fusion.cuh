#pragma once

#include "../ggml-icepick.h"
#include "quantize-types.cuh"

#include "common-context.cuh"
#include "ggml-backend-impl.h"

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// the conv state of a recurrent layer with rollback, from the GET_ROWS of the window at i to the SILU behind the SSM_CONV
// returns the number of nodes after i, or 0
int ggml_cuda_match_ssm_conv_hist(const ggml_cgraph * cgraph, int i, struct ggml_cuda_ssm_conv_state & args, const ggml_tensor *& conv_w, ggml_tensor *& silu_dst);

// the experts of each token, weighted and added up: MUL, then VIEW and ADD for each expert
struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};
bool ggml_cuda_match_moe_weighted_reduction(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_moe_weighted_reduction_match & match);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written in this evaluation by its producer or by another matmul, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);

// [TAG_CONVERT_SCRATCH] where a producer can write its rows as q8_1, or nullptr
// stride_row: blocks from one row to the next, the blocks after the ne[0]/32 blocks of the row are padding and must be zeroed
block_q8_1 * ggml_cuda_convert_dst_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * producer, int64_t & stride_row);

// [TAG_CONVERT_SCRATCH] the rows of a prompt block in the layout of MMQ (block_q8_1_mmq with a scale per 32 values), as a type for
// ggml_cuda_convert_lookup and ggml_cuda_convert_claim. The rows are transposed in blocks of 128 values, so another row length of
// the same data is another layout and gets another type
static inline ggml_type ggml_cuda_type_mmq_d4(const int64_t ne0) {
    return (ggml_type) (GGML_TYPE_COUNT + ne0);
}
// mid-rows: the kernels of a prompt block from 25 rows on and not from 256. A code edit checks 65 copied tokens at once: a layer 487 -> 404 us on
// the RTX 5090. Switch it off with ICEPICK_OFF=mid-rows
static inline bool ggml_cuda_mid_rows() {
    static const bool on = !icepick_off("mid-rows");
    return on;
}
static inline bool ggml_cuda_is_mid_block(const int64_t n_rows) {
    return ggml_cuda_mid_rows() && n_rows >= 25 && n_rows <= 128;
}
// whether the kernels of a prompt block run for so many rows. Not for 129 to 255: there mul_mat_q takes two columns of tiles that can be narrower
// than 128, so its cuts of k are at other columns, and these kernels would add up in another order
static inline bool ggml_cuda_is_prompt_block(const int64_t n_rows) {
    return n_rows >= 256 || ggml_cuda_is_mid_block(n_rows);
}

// row-groups: the joined jobs of Qwen4 for batches that check a draft of 3 to 7 tokens (GGML_MUL_MAT_DRAFT_ROWS). The kernels for up to 4 tokens compute a group of 4
// in each block, and all groups are one job. The matmuls that stay alone take the 4 warps of 1 to 4 columns. So a token gets the sums of a batch of 3 tokens, whatever
// the length of the draft is. 8 tokens on an RTX 5090: a mixer 13.05 -> 7.25 us. More than 8 tokens do not gain: 16 tokens in groups lost 20 % in the joined jobs.
static constexpr int     GGML_CUDA_GROUP_ROWS      = 4;
static constexpr int64_t GGML_CUDA_GROUPS_MAX_ROWS = 8;
extern thread_local bool ggml_cuda_draft_graph; // the graph that this thread optimizes or computes has the mark
void ggml_cuda_draft_graph_set(const ggml_cgraph * cgraph);
static inline bool ggml_cuda_row_groups(const int64_t n_rows) {
    return n_rows > GGML_CUDA_GROUP_ROWS && n_rows <= GGML_CUDA_GROUPS_MAX_ROWS && ggml_cuda_draft_graph;
}
// the matmuls that take mul_mat_vec_q then, in place of the few-row kernels: Q8_0, and the output matrix in Q6_K
static inline bool ggml_cuda_row_groups_mat(const ggml_type type, const int64_t n_rows) {
    return n_rows >= GGML_CUDA_GROUP_ROWS && n_rows <= GGML_CUDA_GROUPS_MAX_ROWS && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K) && ggml_cuda_draft_graph;
}

// with room for the columns that a tile of 128 columns reads behind the last one, see src1_q8_1_padding in ggml_cuda_mul_mat_q
static inline size_t ggml_cuda_mmq_share_nbytes(const int64_t n_rows, const int64_t ne0_padded) {
    return (n_rows*(ne0_padded/QK8_1_MMQ) + 128 + 8)*sizeof(block_q8_1_mmq);
}

// [TAG_CONVERT_SCRATCH] where a producer can write its values as rows of ne0 values in the layout of MMQ (ggml_cuda_type_mmq_d4(ne0)), or nullptr
block_q8_1_mmq * ggml_cuda_convert_dst_mmq_d4(ggml_backend_cuda_context & ctx, const ggml_tensor * producer, int64_t ne0);

// few-rows: the few-row MMQ (Q4_K: 4 to 24 rows) has its own layouts of src1, see quantize.cuh. The kernel that computes src1 writes it in this layout,
// or else the first matmul converts it for the others. Without this each matmul has a job of its own that converts: 8 jobs in a layer of Muse Glimmer.
// Only for plain matmuls with Q4_K or NVFP4 weights: qwen4-q4 has none, its Q4_K weights are all experts. Switch it off with ICEPICK_OFF=few-rows
enum ggml_cuda_few_layout {
    GGML_CUDA_FEW_NONE     = 0,
    GGML_CUDA_FEW_DS4      = 1, // Q4_K
    GGML_CUDA_FEW_NVFP4_Q8 = 2, // NVFP4 with 8-bit src1: only d, and the value order of block_nvfp4
    GGML_CUDA_FEW_NVFP4_Q4 = 3, // NVFP4 with 4-bit src1. The scales of the columns lie behind the rows
};
// the layout that a few-row MMQ of this matmul takes, whether or not it has few rows. NONE: it does not take part
ggml_cuda_few_layout ggml_cuda_few_layout_of(const ggml_tensor * mm);
// the type of these rows for ggml_cuda_convert_lookup and ggml_cuda_convert_claim, rows of another length are another layout
static inline ggml_type ggml_cuda_type_mmq_few(const ggml_cuda_few_layout layout, const int64_t ne0) {
    return (ggml_type) (GGML_TYPE_COUNT + ((int) layout << 24) + ne0);
}
static inline size_t ggml_cuda_mmq_few_nbytes(const ggml_cuda_few_layout layout, const int64_t n_rows, const int64_t ne0) {
    const int64_t ncg = (n_rows + 7)/8;
    return layout == GGML_CUDA_FEW_NVFP4_Q4 ? ncg*(ne0/QK_K)*(2*32 + 8)*16 + ncg*8*sizeof(float) : ncg*(ne0/QK_K)*(4*32 + 4*4)*16; // see MMQ_FEW_FP4_INT4, MMQ_FEW_Q8_1_INT4
}

// [TAG_CONVERT_SCRATCH] where a producer can write its rows for the few-row MMQ, and in which layout, or nullptr. The rows count as written after the call.
// Not for GGML_CUDA_FEW_NVFP4_Q4, which needs the largest value of the whole row first
void * ggml_cuda_convert_dst_few(ggml_backend_cuda_context & ctx, const ggml_tensor * producer, ggml_cuda_few_layout & layout);

// [TAG_CONVERT_SCRATCH] where to write all rows of src1 as type (nbytes) so that the next matmuls find them, or nullptr
void * ggml_cuda_convert_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type, size_t nbytes);
