#!/usr/bin/env python3
"""extract.py <checkout> <out dir>: copies the CUDA headers and kernels for a C++ compiler without CUDA.
The PTX instructions become calls into emu.h, the host code with <<<launches>>> is cut off."""
import os, re, shutil, sys

src, out = os.path.join(sys.argv[1], "ggml/src/ggml-cuda"), sys.argv[2]
os.makedirs(out, exist_ok=True)

def statement_end(s, i):
    """index behind the ; of the asm statement whose ( is at i, strings may hold brackets"""
    depth, in_str = 0, False
    while True:
        c = s[i]
        if in_str:
            i += c == "\\"
            in_str = c != '"'
        elif c == '"':
            in_str = True
        else:
            depth += (c == "(") - (c == ")")
            if depth == 0:
                return s.index(";", i) + 1
        i += 1

def emulate(text):
    t = re.search(r'"\s*(?:\\n\s*)?([a-z0-9_.:]+)', text)
    op = t.group(1) if t else ""
    if op == "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32":
        return "emu_mma_s8_k32(D.x, A.x, B.x);"
    if op == "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32":
        return "emu_mma_s8_k16(D.x, A.x, B.x);"
    if op == "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32":
        return "emu_mma_bf16_k16((float *) D.x, (const int *) A.x, (const int *) B.x);"
    m = re.match(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.(f16|f32)\.f16\.f16\.(f16|f32)$", op)
    if m: # the callers hand in any registers of their tiles
        d = re.findall(r'"\+r"\((\w+\[\d\])\)', text)
        ab = re.findall(r'"r"\((\w+(?:\[\d\])?)\)', text)
        if len(d) != (4 if m.group(1) == "f32" else 2) or len(ab) != 6: # float registers (gdn-half): no check runs these kernels
            return 'emu_unknown("%s");' % op
        return "{ int emu_d[%d] = { %s }; const int emu_a[4] = { %s }, emu_b[2] = { %s }; emu_mma_f16_k16_%s(emu_d, emu_a, emu_b); %s }" % (
            len(d), ", ".join(d), ", ".join(ab[:4]), ", ".join(ab[4:]), m.group(1), " ".join("%s = emu_d[%d];" % (r, i) for i, r in enumerate(d)))
    if op.startswith("prefetch"):
        return "emu_prefetch(p);"
    if "%%smid" in text:
        return "id = emu_smid();"
    m = re.match(r"ldmatrix\.sync\.aligned\.m8n8\.x([124])(\.trans)?\.(?:trans\.)?b16", op)
    if m: # the registers can stand in any order
        regs = re.findall(r'"=r"\((\w+\[\w+\])\)', text)
        addr = text[text.index('"l"(') + 4:text.rindex(")", 0, text.rindex(")"))]
        assert len(regs) == int(m.group(1)), text
        return "{ int emu_r[4]; emu_ldmatrix(%s, %s, emu_r, %s); %s }" % (m.group(1), "true" if "trans" in op else "false", addr,
            " ".join("%s = emu_r[%d];" % (r, i) for i, r in enumerate(regs)))
    if op.startswith("cp.async.cg"):
        return "emu_cp_async(dst, src);"
    if op.startswith("cp.async.commit_group"):
        return "emu_cp_async_commit();"
    if op.startswith("cp.async.wait_all"):
        return "emu_cp_async_wait(0);"
    if op.startswith("cp.async.wait_group"):
        return "emu_cp_async_wait(n);"
    return 'emu_unknown("%s");' % op

def convert(s):
    res, i = "", 0
    for m in re.finditer(r"\basm\s*(?:volatile\s*)?\(", s):
        if m.start() < i:
            continue
        end = statement_end(s, m.end() - 1)
        res += s[i:m.start()] + emulate(s[m.start():end])
        i = end
    return res + s[i:]

cut = {
    "gated_delta_net.cu": "template <typename T, bool KDA, bool keep_rs_t, bool replay = false>\nstatic void launch_gated_delta_net(",
    "mmq.cuh": "template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion>\nstatic void launch_mul_mat_q_impl",
    "fattn-common.cuh": "template <int ncols1>\nvoid launch_fattn_mask_to_KV_max(",
    "fattn-mma-f16.cuh": "// in fattn-balanced.cu, returns whether it was launched",
    "lightning-indexer.cu": "#define LIGHTNING_INDEXER_CASE(",
    "pick.cu": "void ggml_cuda_pick(",
    "gated-delta-net-mma.cu": "template <typename T, int C, int V, int BLOCKS = 1>\nstatic bool init(",
}
for h in ("ggml-icepick.h", "ggml-pick.h", "ggml-same-sums.h"):
    shutil.copy(os.path.join(src, "..", h), os.path.join(out, "..", h))
shutil.copytree(os.path.join(src, "vendors"), os.path.join(out, "vendors"), dirs_exist_ok=True)
for f in sorted(os.listdir(src)):
    if not f.endswith((".cuh", ".h")) and f not in cut:
        continue
    s = open(os.path.join(src, f)).read()
    if f in cut and cut[f] in s:
        s = s[:s.index(cut[f])]
        if f == "gated-delta-net-mma.cu":
            s += "}\n"
    s = s.replace('#include "ggml-cuda/', '#include "')
    if f in ("lightning-indexer.cu", "pick.cu"): # shared arrays of a fixed size: one for all threads
        s = re.sub(r"(?<!extern )\b__shared__ ", "static ", s)
    open(os.path.join(out, f), "w").write(convert(s))

# launches cannot be compiled, and one block at a time needs no order between kernels
open(os.path.join(out, "common-launch.cuh"), "w").write('#pragma once\n#include "common.cuh"\nstatic void ggml_cuda_pdl_sync() {}\nstatic void ggml_cuda_pdl_lc() {}\n')

# without the other headers, for a check of plain C++
s = open(os.path.join(src, "round-fast.cuh")).read()
open(os.path.join(out, "round-fast-only.cuh"), "w").write(s.replace('#include "common.cuh"\n', ""))
