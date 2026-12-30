#pragma once

// GGML_HINT_SAME_SUMS for GGML_OP_FLASH_ATTN_EXT, which has no field for a hint: the index in op_params, 1 = set.
// The CUDA jobs of a look back share its parts of the cache by the number of queries, and with it the order of the sums changes.
// With the hint 9 to 16 queries are shared as 8 queries are, so a query gets the same bits. With 8 heads for each head of K 5 to 8 queries take the tiles of 3, not their cuts.
#define GGML_FLASH_ATTN_SAME_SUMS 8
