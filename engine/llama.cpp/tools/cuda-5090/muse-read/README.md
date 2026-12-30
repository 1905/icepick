# muse-read: reading kernels for Muse Glimmer, tested alone

Three kernels for prompt blocks of 256 tokens and more, each in a header that both the test program here and the engine use. `to-engine.py` writes the engine's headers from them
(`ggml/src/ggml-cuda/mmq-{q4-flow,q4-int8,fp4-flow}-kernel.cuh`): change the file here, run it, never change the copy.

| File | In the engine | What |
|---|---|---|
| `x7l` | `ICEPICK_ON=q4-flow` | Q4_K, exact weights, inputs rounded as in `mul_mat_q` |
| `l8l` | `ICEPICK_ON=q4-int8`, `q4-int8-glu` | Q4_K as int8 with one scale per 128 values on both sides, twice the error of the arithmetic |
| `n8.cu` with `l8l.cuh` | `ICEPICK_ON=nv-int8` | the same with NVFP4 weights, for the attention of the NVFP4 file |
| `f5l` | `ICEPICK_ON=fp4-flow` | NVFP4 weights times 4-bit inputs, weights by the tensor copy unit |
| `tensor-copy.cu` | | what a tensor copy puts into shared memory, for box widths and swizzles |

Each program compares 48 x 48 results with exact sums on the CPU and times 12 launches:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -ldl -o x7l x7l.cu
./x7l <gate.q4k> <up.q4k> <x.f16> 6656 19968        # raw rows of two matrices and the FP16 inputs [tokens][6656] of one block
./x7l <down.q4k> <down.q4k> <x.f16> 19968 6656 one  # one matrix
```

A wrong sum shows as `error` far above 0.66 % (`x7l`), 1.2 % (`l8l`) or 0.00001 % (`f5l`, against the inputs that the program rounded itself).
