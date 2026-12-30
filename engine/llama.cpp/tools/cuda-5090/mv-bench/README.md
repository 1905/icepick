# Time of the matmul kernels on one RTX 5090

`mv-bench` times the matrix-vector kernels of Qwen4-35B-A3B at their real shapes, alone and in the order of the model.
It needs no model file, about 5 GB of GPU memory and Ubuntu 24.04 or newer.

```sh
mkdir mvb && tar --zstd -xf mv-bench-<commit>.tar.zst -C mvb && cd mvb
./run.sh          # stops after 85 s at the latest, writes results.txt
./run-ops.sh gemm fusion     # the same kernels against the CPU
```

`run.sh` starts the bench once for each set of switches. The table at the end shows the time per job and the difference
to the first run, in which all changes are off.

| Switch | Default | What it does |
|---|---|---|
| `ICEPICK_OFF=early-load` | on | the first thread blocks request their weights before they wait for the job before |
| `ICEPICK_OFF=early-next` | on | the mat-vec kernel lets the next job start when it has read its weights |
| `ICEPICK_OFF=whole-rows` | on | Q8_0 and F32 matrices of a few MB: all loop iterations of a row load at once, one warp for 4 rows of 256 values |
| `ICEPICK_OFF=q4k-moe` | on | the Q4_K and Q5_K expert kernels request all words of a loop iteration at once |
| `ICEPICK_ON=long-row` | off | rows of 8,192 values with 32 warps instead of 4. Changes the order of the sums, so the last digits differ |
| `ICEPICK_ON=expert-rows` | off | requests the rows of an expert as soon as its id is known. Same bits, not measured yet |

The kernels of the mixer (hyper-connections, `ggml/src/ggml-cuda/qwen4.cu`) have their own runs, about 45 seconds:

```sh
./run.sh mixer
```

| Switch | Default | What it does |
|---|---|---|
| `ICEPICK_OFF=mixer` | on | all three kernels below |
| `ICEPICK_OFF=mixer-in` | on | residual update, norm and conversion in one job, 1 to 5 rows |
| `ICEPICK_OFF=mixer-down` | on | the Q8_0 down matmul loads its weights before it waits. With 5 rows also no conversion job in front of it |
| `ICEPICK_OFF=mixer-up` | on | scale, SiLU, conversion, up matmul, gate, mean and conversion in one job, 1 to 5 rows |
| `mixer-tall` | on | 4 in place of 2 rows of the down matrix in a thread block, 1 to 4 rows. Same bits, not measured yet |
| `ICEPICK_ON=mixer-split` | off | 2 in place of 5 tokens in a thread block of `mixer-up`. Same bits, not measured yet |

With 5 rows `mixer-down` needs the rows that `mixer-in` writes: in the run `mixer-down` the 5-row case is the old kernel.

`mixer q8_0` is a chain of 88 mixers without anything between them, `+ block` has the two large matmuls of a recurrent layer
between them. The time is for one mixer, or one mixer and its block.

How to read it:

- `# BITS: the same in all runs` must be there. Runs with `~` in front of the name are not compared.
- `before-again` against `before` and `all-again` against `all` are the noise. Small jobs can differ by 10 % between two starts.
- `8 layers` is one round over six recurrent and two attention layers, `drafter` one pass of the MTP block with the output matrix.
- `GB/s` of `q6_K 2048x248320` is the read speed of the card. Below 1,600 the host is slow, use another one.

`check_code.py <build>/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir` checks the machine code without a GPU, see its header.
`build.sh` packs the bench with the libraries of a finished build.
