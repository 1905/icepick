# mm-bench: the kernels of a prompt block, old and new

Times the products of a prompt block of 1,024 tokens at their real sizes on one RTX 5090, the running memory (gated delta net)
and the look back over 24,000 old words: the scores of the index and the attention over the picked words. `apart` means that
neighbouring words pick different old words, `alike` that they have half of them in common. `mixer` is all that happens around a block of the model (update of the four lanes, norm, products, gate, blend),
`mixer cold` the same with 128 MB of other weights read in between, `memory out` and `look out` are the gates behind the running memory and the look back with their product. Takes less than 90 seconds and needs no model file.

```sh
tar --zstd -xf mm-bench-<commit>.tar.zst -C bench && cd bench && ./run.sh
```

- `before` runs with `ICEPICK_OFF=q8-ring,expert-pairs,gdn-chunks,round-fast,index-wide,prompt-mixer,hc-inplace,prompt-norm-gate,prompt-gated,prompt-down,look-balance,q8-line,q8-parts,top-k-one,lists-and-mask,expert-prefetch,mixer-prefetch,norm-by-token`, `after` with everything on. Both run twice.
- `tile-128`, `tile-64`, `tile-32` force one tile of the Q8_0 kernel. If one of them is faster than `after` for a matrix, the
  estimate in `mmq_ring_cost` (`ggml/src/ggml-cuda/mmq-ring.cu`) picks the wrong tile for it.
- `./each.sh` switches off every gain of the branch `n-read2` alone, in its own case and in `layer`: three small whole layers, so that
  every product runs behind the job that it has in front in the model. A gain that is a loss there is not a gain.
- `ms per block` is the sum over the jobs of one prompt block, counted from a recording of the model.
- `# BITS: the same in all runs` means that old and new kernels gave the same results, bit for bit.
- The last lines name the new kernels that were really used.

`ARGS="--cols 300" ./run.sh` does the same for the rest of a prompt. The Q8_0 and memory kernels need 256 tokens or more.

Two more programs in the package, on the same card:

- `LD_LIBRARY_PATH=. ./test-job-fusion` compares joined jobs with single nodes bit for bit, up to 1,024 tokens. It covers
  `gdn-inputs` and `share-conv-prompt`, which only exist inside of a graph. It ends with `0 failed`.
- `./run-ops.sh gemm recurrent fusion attention` compares every op of the model with the CPU, within a tolerance.

`build.sh <source dir> <build dir> <package.tar.zst>` packs it from a finished CUDA build.
`../mm-check/run.sh <checkout> <work dir>` compares old and new kernels on the CPU, without a GPU.
