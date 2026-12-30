#pragma once

// A mark on the GGML_OP_MUL_MAT nodes of a batch that checks a draft of 3 to 7 tokens of Qwen4: the index in op_params, 1 = set.
// On CUDA the 4 to 8 columns then take the jobs that are made for up to 4 tokens, in groups of 4 (row-groups). These jobs give a
// token the bits that it has in a batch of 3. The look back does not: its cuts follow the number of queries. Not a ggml_op_hint,
// because a matmul with a hint is not joined with its neighbours.
#define GGML_MUL_MAT_DRAFT_ROWS 2
