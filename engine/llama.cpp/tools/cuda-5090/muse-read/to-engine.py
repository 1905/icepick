"""to-engine.py: the kernels of this folder as headers of the engine: names, early start, flags cleared by the job of the columns, only for compute capability 12.0"""
import re
import os; B, E = os.path.dirname(os.path.abspath(__file__)) + "/", os.path.dirname(os.path.abspath(__file__)) + "/../../../ggml/src/ggml-cuda/"
def guard(s, head): # body of a kernel only for Blackwell
    a = s.index(head); b = s.index("{\n", a) + 2; depth = 1; i = b
    while depth: depth += {"{": 1, "}": -1}.get(s[i], 0); i += 1
    return s[:b] + "#if __CUDA_ARCH__ >= 1200\n" + s[b:i - 1] + "#else\n    NO_DEVICE_CODE;\n#endif // __CUDA_ARCH__ >= 1200\n}" + s[i:]
def convert(src, dst, big, small, names, arch="#if __CUDA_ARCH__ >= 1200"):
    s = open(B + src).read()
    s = s.replace("#ifndef L8_OFFSETS\n#define L8_OFFSETS l8_mma_o16\n#endif\n", "").replace("L8_OFFSETS(", "l8_mma_o(")
    if "l8_mma_o16" in s: a = s.index("// the same with FP16 sums over the 16 products"); s = s[:a] + s[s.index("template <int J>", a):]
    s = s.replace("#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cstdint>\n", '#include "common.cuh"\n#include "common-launch.cuh"\n\n#include <cstdint>\n')
    for a, b in names: s = s.replace(a, b)
    s = s.replace("L8_", big + "_").replace("l8_", small + "_")
    s = s.replace("all 0 between two jobs", (names[1][1] if len(names) > 1 else "the host") + " clears them")
    n0 = s.count("const int nstages, const int ncols) {\n"); assert n0 == len(names) - 1, n0
    s = s.replace("const int nstages, const int ncols) {\n", "const int nstages, const int ncols, int * flag, const int nflags) {\n    ggml_cuda_pdl_sync();\n    if (blockIdx.x == 0 && blockIdx.y == 0) {\n        for (int i = threadIdx.x; i < nflags; i += 256) { flag[i] = 0; }\n    }\n")
    s, n1 = re.subn(r"\n +__syncwarp\(\);\n +if \(lane == 0\) \{ \*\(volatile int \*\) flag\([kq]\) = 0; \}", "", s); assert n1 == 1, n1
    s, n2 = re.subn(r"    __syncthreads\(\);\n    if \(at.n <= 0\) \{ return; \}\n", "    __syncthreads();\n    ggml_cuda_pdl_sync();\n    if (at.n <= 0) { return; }\n", s, count=1); assert n2 == 1
    for _, n in names: s = guard(s, "static __global__ void " + n + "(")
    s = s.replace("#if __CUDA_ARCH__ >= 1200\n", arch + "\n").replace("#endif // __CUDA_ARCH__ >= 1200", "#endif // " + arch.split(" ", 1)[1])
    assert s.count("ggml_cuda_pdl_sync") == len(names) and not re.search(r"_x[45678]l?\b|_f5l?\b|\bl8|L8_", s), re.findall(r".*(?:_x[45678]l?\b|_f5l?\b|\bl8|L8_).*", s)[:3]
    open(E + dst, "w").write(s); print(dst, len(s.splitlines()), "lines")
convert("x7l.cuh", "mmq-q4-flow-kernel.cuh", "Q4F", "q4f", [("mul_mat_x7", "mul_mat_q4_flow"), ("quantize_x4", "quantize_q4_flow")])
convert("l8l.cuh", "mmq-q4-int8-kernel.cuh", "Q4I", "q4i", [("mul_mat_l8", "mul_mat_q4_int8"), ("quantize_l8", "quantize_q4_int8")])
convert("f5l.cuh", "mmq-fp4-flow-kernel.cuh", "FP4F", "fp4f", [("mul_mat_f5", "mul_mat_fp4_flow")], "#ifdef BLACKWELL_MMA_AVAILABLE")
