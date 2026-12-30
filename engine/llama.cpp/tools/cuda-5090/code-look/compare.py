#!/usr/bin/env python3
"""compare.py OLD_DIR NEW_DIR [NAME...]: the same kernels from two compilers, FILE.sass.gz in both. Prints which are not the same code.

"changed": instructions old new, stall clocks old new, highest register old new, then a mark for each kind of instruction whose number
changed and that can change results: ffma, fmul, fadd, mufu, i2f, f2f."""
import collections, glob, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import look

def clean(i): return re.split(r"\s[&?]", i.text)[0].strip()
def short(d): return re.sub(r"\(anonymous namespace\)::|_INTERNAL_\w+::|\(.*$", "", d.replace("(anonymous namespace)::", "").replace("(ggml_type)", "t").replace("(ggml_prec)", "p").replace("(ggml_op)", "op").replace("(bool)", ""))[:100]
def one(a):
    old, new, b = a
    A, B = look.parse(f"{old}/{b}.sass.gz"), look.parse(f"{new}/{b}.sass.gz")
    da, db = dict(zip(look.demangle(list(A)), A)), dict(zip(look.demangle(list(B)), B))
    same, lines, tot = 0, [], [0, 0, 0, 0]
    for d in da:
        if d not in db: lines.append(f"    only in {old}: {short(d)}"); continue
        x, y = ([i for i in F[n] if i.op != "NOP"] for F, n in ((A, da[d]), (B, db[d])))
        sx, sy = (sum(max(i.stall, 1) for i in c) for c in (x, y))
        tot = [p + q for p, q in zip(tot, (len(x), len(y), sx, sy))]
        if [(clean(i), i.stall, i.wait) for i in x] == [(clean(i), i.stall, i.wait) for i in y]: same += 1; continue
        rx, ry = (max([int(r) for i in c for r in re.findall(r"\bR(\d+)\b", i.text)] or [0]) for c in (x, y))
        cx, cy = (collections.Counter(i.op for i in c) for c in (x, y))
        marks = " ".join(f"{k} {cx[k]}->{cy[k]}" for k in ("FFMA", "FMUL", "FADD", "MUFU", "I2FP", "F2F", "F2FP", "HMMA", "IMMA") if cx[k] != cy[k])
        lines.append(f"    {len(x):5d} {len(y):5d} | {sx:6d} {sy:6d} | R{rx} R{ry} | {short(d)} {marks}")
    return b, len(da), same, tot, lines

def main():
    old, new = sys.argv[1:3]
    names = sys.argv[3:] or [os.path.basename(f)[:-8] for f in sorted(glob.glob(f"{new}/*.sass.gz")) if os.path.exists(f"{old}/{os.path.basename(f)}")]
    with ProcessPoolExecutor(6) as ex:
        for b, n, same, tot, lines in ex.map(one, [(old, new, b) for b in names]):
            print(f"## {b}: {n} kernels, {same} the same code; instructions {tot[0]} -> {tot[1]}, stall clocks {tot[2]} -> {tot[3]}")
            print("\n".join(lines))
if __name__ == "__main__": main()
