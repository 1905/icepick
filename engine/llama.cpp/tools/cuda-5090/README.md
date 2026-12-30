# CUDA check of the Qwen4-35B-A3B kernels on one RTX 5090

This folder holds the script of the test package `cuda-5090-<commit>.tar.zst`. The package checks the CUDA
kernels that Qwen4-35B-A3B (UD-Q4_K_XL) uses against the CPU, at the real sizes and weight types of the model.
It needs no model file. All inputs are random.

## What it runs

`test-backend-ops` with `TEST_BACKEND_OPS_SET=qwen4exp`. The cases are in `tests/test-backend-ops/*.cpp`, in the
functions `add_qwen4exp_cases_*`. Token counts: 1, 2, 3, the counts on both sides of each kernel choice, and 1,024.

| Group | Cases |
|---|---|
| `gemm` | Every matmul of the model: Q8_0 trunk, Q4_K/Q5_K/Q6_K experts (256 experts, 8 used), Q6_K output, the all-Q5_K MTP block, F32 router, BF16 indexer and PLE |
| `fusion` | Hyper-connection mixer and combine, conv history with replay, gated delta net with its inputs, output gates, q/k norm + RoPE + cache write, gate/up/SwiGLU, router, down projection with sum |
| `attention` | Indexer (4 heads), cell lists and masks, attention over cell lists with an F16 cache of 65,536 cells |
| `recurrent` | Conv over 8,192 channels, gated delta net with and without replay |
| `conv` | PLE depthwise conv (F16 kernel, dilation 3) |
| `other` | Hyper-connection ops, RMS norm, top-k over block scores, embedding rows |

Kernel choices on an RTX 5090 that the token counts cover:

- Dense quantized matmul: MMVQ up to 4 (Q8_0), 3 (Q4_K, Q6_K) or 2 (Q5_K) columns, few-row MMQ up to 24 columns
  (only for inputs of 2,048 values or more), MMQ from 25.
- Expert matmul: MMVQ up to 8 tokens, few-row MMQ 9 to 24, MMQ from 25.
- F32 and BF16 matmul: MMVF up to 8 columns, then MMF or cuBLAS.
- Indexer: vector kernel below 8 tokens, tile kernel from 8.
- Top-k: bitonic sort up to 512 columns, CUB sort up to 4,096 (one row), radix select above.
- Conv history: one fused kernel in tiles of 64 tokens. More than 64 tokens that all stay pending run as single ops.
- Cell lists: one list per token up to 8 tokens, one list per group of 8 tokens above.

## How to run it

On a host with one RTX 5090, an NVIDIA driver for CUDA 12.8 or newer and `zstd`. The programs need Ubuntu 24.04
(glibc 2.39) or newer; inside a container use the engine image or `ubuntu:24.04` with the GPU passed in.
`libgomp.so.1` is in the package.

```sh
mkdir cuda-5090 && tar --zstd -xf cuda-5090-*.tar.zst -C cuda-5090
cd cuda-5090 && ./run.sh
```

The run stops after 8 minutes (`BUDGET=470` seconds). All 519 cases pass CPU against CPU in about 160 s with
8 threads of a Ryzen 9 3900, so a GPU run should take 2 to 3 minutes. It needs about 6 GB of GPU memory and 8 GB of RAM.
The CPU does the reference result, so a host with 8 or more fast cores finishes sooner. The script uses the CPU
limit of the container. Run single groups with `./run.sh fusion attention`.

## How to read the result

One line for each problem, then one count line for each group:

```
FAIL fusion [ADD] ERR = 0.1 > 0.0005   QWEN4EXP_HC_MIXER(wtype=q8_0,n_tokens=3,head=0)
CRASH gemm MUL_MAT(type_a=q5_k,...) (exit code 134, ...)
UNSUPPORTED attention LIGHTNING_INDEXER(...)
# fusion: 109 ok, 1 failed, 0 unsupported, 61 s
# total: 518 ok, 1 failed, 0 unsupported, 0 stopped runs, 140 s
```

- `FAIL`: the GPU result differs from the CPU result by more than the limit of the case. This is a kernel bug or
  a wrong fusion. Run the case again alone:
  `TEST_BACKEND_OPS_SET=qwen4exp LD_LIBRARY_PATH=. ./test-backend-ops -b CUDA0 -o '<the case string>'`.
  Run it with `GGML_CUDA_DISABLE_FUSION=1` too. If it then passes, the fusion is wrong, not the kernel.
- `CRASH`: the program stopped in this case. The cases behind it in the group did not run. The reason is at the
  end of `logs/<group>.err`.
- `TIMEOUT`: the budget ended. Run the group again alone.
- `ERROR`: the exit code or the count "N/M tests passed" of the program does not fit the cases that `run.sh` read.
- `UNSUPPORTED`: the backend refuses the op. In the model this op would run on the CPU, which is slow.
- Exit code 0 means no `FAIL`, `CRASH`, `TIMEOUT` or `ERROR`. `test-run.sh` checks this with stand-ins for the program.

The full output of each group is in `logs/`. Keep that folder with the result.

## Same bits with joined jobs

`LD_LIBRARY_PATH=. ./test-job-fusion` runs the small jobs between the matmuls three times on the GPU: joined as in the engine,
joined as before `qwen4-tail.cu`, and node by node, where nothing can be joined or shared. It must end with
`330 graphs with the same bits, 0 failed`. A line `FAIL <pattern> n=<rows>: run <r> differs in output <o> from <reference>` means
that a joined job changes the result: run 0 and 1 are single launches, run 2 captures the CUDA graph, run 3 replays it.

The patterns `router`, `ffn_tail` and `look` are only compared with the jobs before `qwen4-tail.cu`. The engine never computed them
node by node: `topk_moe_cuda`, `moe_weighted_reduction` and `rms_norm_mul_rope` of llama.cpp already joined them, with another order
of the roundings. A pattern that computes NaN counts as failed, because equal NaN prove nothing.
`./test-job-fusion gdn_out` runs one pattern. With `ICEPICK_OFF=small-fuse` (or another name) the join is left out.

`./diag.sh router` shows for one pattern which values differ, in hex, and whether each way gives the same bits every time.

Run it a second time with `ICEPICK_OFF=hc-conv,conv-in-producer`: the first matmul then converts the shared rows, not the job
in front of it, and their memory is reserved later.

`./tail-bench.sh` times the joined small jobs of `qwen4-tail.cu` against the single jobs, about 25 seconds for all patterns with
1 to 5 rows, and says whether all runs gave the same bits. Their names for `ICEPICK_OFF`: `memory-in` (start of a recurrent
layer), `ffn-tail` (end of the expert block), `router-top8` (scores and choice of the experts; `router-early` only moves its
weight loads behind the wait), `index-select` (choice of the old blocks for the look back), `look-in` and `look-norm` (small
matmuls, then norms and rotations at the start of a look-back layer). The server log says at its end how many jobs of each kind
were joined.

`jobs.py` counts the GPU jobs of one writing step without a GPU, see the top of the file.

## The first answer after a start, and the change between two chats

`first-answer.py` times both on the real model, see the top of the file. It needs only `python3` and unpacked engines:

```sh
python3 first-answer.py --model /models/<first shard>.gguf new=/bench/<engine> old=/bench/<engine>,ICEPICK_OFF=kernel-ahead,blas-ahead,nextn-host,outputs-ahead,state-ahead
```

What a start leaves for the first request, and the name of each repair for `ICEPICK_OFF`:

- `nextn-host`: a decode with new settings pinned and cleared 129 MiB of memory for its outputs, and the first writing step again 133 MiB.
  128 MiB of it are the rows for the guesser, which stay on the GPU. They are not allocated any more.
- `outputs-ahead`: the graphs are planned with the final settings, and the memory of the outputs is pinned, before the server is ready.
- `kernel-ahead`: CUDA loads a kernel at its first use, 1 to 2.5 ms each. A thread loads those of this model while the weights are
  loaded. The list is `ggml/src/ggml-cuda/qwen4-kernels.inc`, made by `first-kernels.py`. After a kernel got a new name or other
  template arguments, make it again (cover every number of rows from 1 to 256, long prompts and copied text). With `-lv 4` the server log says at its end how many of them were not found and names the
  kernels that were loaded later. The recorder engine (`ICEPICK_XRAY`) wraps the same CUDA function and loads nothing ahead.
- `blas-ahead`: the same thread calls cuBLAS once with the sizes of the model.
- `warm-rows` (`ICEPICK_ON`, off): one more warm-up run with 40 tokens before the server is ready, for what is left.

The change between two chats:

- `state-ahead`: the state of the old chat goes to memory that was pinned while the server was idle, and the server does not wait for
  the copy. RTX 5090, chat of 25,000 tokens: 172 to 74 ms until the first word of the other chat, 125 to 85 ms on the way back. It holds
  one more block of pinned memory, 1.25 times the size of the state: about 1 GB for 25,000 tokens.

## Short follow-up messages

`follow-up.py` sends one conversation as an agent does and splits the time to the first word of each request, see the top of the file:

```sh
python3 follow-up.py --model /models/<first shard>.gguf --pause 0,0.3 new=/bench/<engine> old=/bench/<engine>,ICEPICK_OFF=pin-pause,ckpt-size,big-pages
```

- `pin-pause`: `ckpt-store` pins new memory for the checkpoints right after an answer. Some hosts pin 8 GB/s, others 1 GB/s, and the
  server cannot take the next request meanwhile. The server log says how long it takes, in ms per MiB. Above 0.3, memory is only
  pinned in a longer pause, and checkpoints without a pinned block use normal memory.
- `ckpt-size`: blocks are prepared for the largest checkpoint of a request. Before, each follow-up pinned one more itself, on every host.
- `big-pages`: normal memory for checkpoints and chat states in large pages.

## Without a GPU

`BACKEND=CPU ./run.sh` runs the same cases on the CPU against the CPU. This checks that the cases build valid
graphs. It says nothing about CUDA.

## Ampere and Ada (RTX 30, RTX 40)

The kernels in this folder were written for the RTX 5090. Those that need no newer instruction also run on compute capability 8.6 and 8.9, see
`ggml/src/ggml-cuda/icepick-cards.cuh`. `ICEPICK_OFF=ampere-kernels` switches all of them off at once there, and changes nothing on a 5090. One at a time:

| Name for `ICEPICK_OFF` | What it switches off |
|---|---|
| `join-products` | Muse: queries, keys, values and gate, or gate and up, in one job |
| `few-rows` | Muse: matmuls with 4 to 24 rows share the converted ones |
| `copy-rows` | Muse: Q4_K with 25 to 72 rows |
| `look-window`, `look-sums`, `look-groups` | Muse: the look back of a prompt. The last two change the text a little, they add up more exactly |
| `q8-ring` (all), `q8-flow`, `q8-parts` | Qwen4: Q8_0 matrices of a prompt |
| `expert-pairs` (all), `experts-flow`, `expert-tiles` | Qwen4: the experts of a prompt |
| `prompt-mixer`, `prompt-norm-gate`, `prompt-gated`, `hc-inplace` | Qwen4: the jobs between the matmuls of a prompt |
| `gdn-chunks` | Qwen4: the running memory of a prompt, from 64 SMs on |
| `look-balance`, `top-k-one`, `lists-and-mask` | Qwen4: the look back of a prompt |
| `share-conv-prompt` | Qwen4: matmuls of a prompt share the converted rows (this one also counts on a 5090) |
| `mixer` (all), `mixer-up`, `mixer-down`, `mixer-in` | Qwen4: the mixer while writing |
| `memory-in`, `router-top8`, `ffn-tail`, `index-select`, `look-in`, `look-norm` | Qwen4: the small jobs while writing |

`ICEPICK_ON=dp4a-t16` is a second kernel for Q4_K with 2 to 16 rows, for a comparison. It is off.

On the card, `./test-muse-jobs --check --layers 1` and `./test-job-fusion` compare the joined jobs with single ones bit for bit, and `./test-backend-ops` compares
every operation with the CPU.

## Prompt reading speed of two engines

`prefill_ab.py` compares two engine bundles on the real model with the shipped flags. It needs only `python3`, both
bundles unpacked, and the model file. It stops after 290 seconds; with 20 s per model load it takes about 2.5 minutes.

```sh
python3 prefill_ab.py --model /models/<first shard>.gguf --main /bench/next-8d6099a --branch /bench/<bundle of the branch>
```

It reads prompts of 1,000, 8,000, 25,000 and 50,000 tokens without the prompt cache, in three rounds (main, branch,
branch, main, main, branch), and prints `prompt_ms` with the difference per round. `RESULT: same results` means that the
first token, its 10 best log probabilities, 200 generated tokens and the accepted drafts are identical in all rounds.
`main` is also compared with itself, so a difference between two rounds of `main` is noise and not a bug of the branch.
`INCOMPLETE` means that something was not compared, for example a prompt without log probabilities.

The shipped flags guess two tokens. For the new guessing depth of the branch add
`--branch-flags="--spec-draft-n-max 4 --spec-draft-n-base 2"`. Text and drafts are then printed but not compared.

## How the package is built

`build.sh <commit>` on the build host makes the engine bundle and this package from one pushed commit. It uses
`engine/scripts/build-pod.sh` and `engine/scripts/build-pod.sh` of the icepick repository, so the compiler image and the CMake flags are those of
the shipped engine. The package holds `test-backend-ops`, the shared libraries of ggml (CUDA for compute capability 12.0
only, cuBLAS inside), the CPU variants, `libgomp.so.1`, the scripts and `BUILD` with the commit.
