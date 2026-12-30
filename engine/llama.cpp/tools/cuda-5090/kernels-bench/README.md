# kernels-bench: the kernels of 0.2, old against new

One package, one RTX 5090, no model, about 3 minutes. `run.sh` compares the library of release 0.1 with the new one in the same run: every switch alone, then all
together, the baseline before, between and after them. It stops by itself after `BUDGET` (225) seconds and writes `$OUT/v02-kernels.txt`.
`pack.sh` packs it from a finished build that has `test-job-fusion` and the `cuda-5090` package of 0.1.

On by default, `ICEPICK_OFF=<name>` switches one off:

| Name | What it does | On the RTX 5090, 23 December 2026 |
|---|---|---|
| `mid-rows` | the kernels of a prompt block from 25 to 128 rows, for the 65 copied words of a code edit. 129 to 255 rows and 2048 x 8192 with up to 48 rows stay on the old way | layer with 65 rows -17 % |
| `q8-flow` | 8 bit products of a prompt block: no conversion to float, no divisions and few addresses in the loop | 2048 x 12288 -10 % |
| `experts-flow` | experts of a prompt block in Q4_K: the next step is loaded while this one is multiplied | -9.5 % |

Measured on the same day, lost and removed again (the code is in the history, branch `r2-kernels`). All of them kept the bits:

| Idea | Result |
|---|---|
| `q8-spread`: the copies of the next stage between the products | 7 % slower than `q8-flow` alone |
| `q8-flow` with 16 warps / in the products in parts (`q8-flow-parts`) | +4 % / 0 to +2.6 % |
| `experts-flow` for Q5_K, for Q6_K (`experts-flow-q6`) | +2 to +7 %, +15 % |
| `ids-once`: the down product of the experts takes the sorted ids of gate and up | 0 % |
| `round-write`: three kernels of a writing step round with additions | 0 to -1 % |
| `gamma-ahead`: the norm of the mixer loads its weights before the job in front has ended | +4.5 % with 3 rows |

`rates.cu` measures how many results per clock and SM the instructions give that limit our kernels. Its rows for the conversions between integer
and float are wrong: the compiler removes those loops.
