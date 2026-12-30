# code-look: what the compiler made of our kernels

Reads the machine code of `sm_120`, no GPU needed. Get it from an object file of a build, in the builder image:

```sh
cuobjdump -sass <file>.cu.o | gzip > new/<file>.sass.gz
```

| Tool | What it does |
|---|---|
| `look.py FILE REGEX [--dump START:END]` | Instructions by unit, registers and loops of the kernels whose name matches. `--dump` prints the code with stall counts and the barriers that an instruction waits for |
| `compare.py OLD_DIR NEW_DIR` | The same kernels from two compilers: instructions, stall clocks, registers, and the number of float and tensor instructions |
| `sim.py FILE REGEX --path A:B[,C:D] --warps N` | Estimates the clocks of a path through the code when N warps share a quarter of an SM, and shows how busy each unit is |

`sim.py` is a model. It knows stall counts, barriers, the speed of the units and fixed latencies. It does not know cache misses, bank conflicts and waits for other SMs.
Against the card it was 1.35 times too fast for the old `q8_0 2048x12288` and for the running memory. Use it to compare two forms of a kernel, not for times.
Take the path by hand: leave out branches that a step does not take, and one of the two sides of an `if`.
