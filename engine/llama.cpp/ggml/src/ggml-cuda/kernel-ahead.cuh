#pragma once

// CUDA loads a kernel when it is used for the first time, which takes about 2.5 ms for each one: 0.2 s of the first answer after
// a start, and again for the first prompts of other sizes. This loads the kernels that Qwen4-35B-A3B uses with a thread of its
// own while the weights are loaded, and then calls cuBLAS once with the sizes of the model, because its first call is slow too.
// ICEPICK_OFF=kernel-ahead or blas-ahead: as before. Returns at once, only the first call does something.
void ggml_cuda_kernel_ahead(int device);

// a kernel is launched for the first time, for the log
void ggml_cuda_kernel_ahead_first_use(const void * kernel);

// logs what was loaded ahead, and what was not
void ggml_cuda_kernel_ahead_log();
