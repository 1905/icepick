#!/usr/bin/env python3
"""look.py: reads machine code of sm_120 (cuobjdump -sass, with encodings) and prints the loops of a kernel.

    look.py FILE.sass[.gz] REGEX [--loops] [--dump START:END] [--min N]

For each kernel: instructions, registers, spills. For each loop (a branch backwards): instructions by unit, the stall counts in the
code and the places that wait for a memory or tensor result. The control bits are at 105 to 125 of an instruction:
stall 4, yield 1, write barrier 3, read barrier 3, wait mask 6, reuse 4 bits (arXiv 2611.24437).
"""
import collections, gzip, re, subprocess, sys

INS = re.compile(r"^\s+/\*([0-9a-f]{4,5})\*/\s+(.*?);?\s*/\* 0x([0-9a-f]{16}) \*/")
HI  = re.compile(r"^\s+/\* 0x([0-9a-f]{16}) \*/")

class Ins:
    __slots__ = ("addr", "text", "op", "full", "stall", "yld", "wb", "rb", "wait", "pred", "target")

def parse(path):
    f = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    funcs, cur, last = collections.OrderedDict(), None, None
    for line in f:
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = funcs.setdefault(m.group(1), []); continue
        if cur is None: continue
        m = INS.match(line)
        if m:
            i = Ins(); i.addr = int(m.group(1), 16); i.text = m.group(2).strip()
            t = i.text; i.pred = None
            p = re.match(r"@(!?U?P\w+)\s+(.*)", t)
            if p: i.pred, t = p.group(1), p.group(2)
            i.full = t.split()[0] if t else ""; i.op = i.full.split(".")[0]
            b = re.search(r"0x([0-9a-f]+)", t) if i.op in ("BRA", "CALL", "BRX") else None
            i.target = int(b.group(1), 16) if b else None
            last = i; cur.append(i); continue
        m = HI.match(line)
        if m and last is not None:
            c = int(m.group(1), 16) >> (105 - 64)
            last.stall = c & 15; last.yld = (c >> 4) & 1; last.wb = (c >> 5) & 7; last.rb = (c >> 8) & 7; last.wait = (c >> 11) & 63
            last = None
    return funcs

UNIT = [("tensor", r"^(IMMA|HMMA|BMMA|FMMA|MMA)"), ("lds/ldsm", r"^(LDS|LDSM|LDSMT)$"), ("sts", r"^STS"), ("global", r"^(LDG|STG|LD|ST|LDGSTS|ATOM\w*|SUATOM|RED)$"),
        ("cp.async", r"^LDGSTS"), ("local", r"^(LDL|STL)"), ("i2f", r"^(I2F|I2FP)"), ("f2i/f2f", r"^(F2I|F2F|F2FP|FRND)"), ("mufu", r"^MUFU"),
        ("fp", r"^(FMUL|FADD|FFMA|FMNMX|FSEL|FSETP|FCMP|FSWZADD|BFMA|HFMA2|HADD2|HMUL2|HMNMX2)"), ("dot", r"^(VIDP4A|IDP|IDP4A)"), ("shfl", r"^SHFL"),
        ("barrier", r"^BAR"), ("uniform", r"^U"), ("branch", r"^(BRA|EXIT|CALL|RET|BREAK|BSYNC|BSSY|WARPSYNC|BPT)"), ("int", r".")]
def unit(i):
    for n, r in UNIT:
        if re.match(r, i.op): return n

def loops(code):
    at = {i.addr: k for k, i in enumerate(code)}
    out = []
    for k, i in enumerate(code):
        if i.op == "BRA" and i.target is not None and i.target < i.addr and i.target in at: out.append((at[i.target], k))
    return out

def describe(code, label):
    c = collections.Counter(unit(i) for i in code)
    waits = [i for i in code if i.wait]
    print(f"  {label}: {len(code)} instructions, {sum(max(i.stall, 1) for i in code)} clocks of stall counts, {len(waits)} wait for a barrier; " +
          ", ".join(f"{k} {v}" for k, v in c.most_common()))

def demangle(names):
    return subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")

def main():
    a = sys.argv[1:]
    dump = a[a.index("--dump") + 1] if "--dump" in a else None
    least = int(a[a.index("--min") + 1]) if "--min" in a else 20
    funcs = parse(a[0])
    for name, d in zip(funcs, demangle(list(funcs))):
        code = funcs[name]
        if not re.search(a[1], d): continue
        regs = max([int(x) for i in code for x in re.findall(r"\bR(\d+)\b", i.text)] or [0])
        u = max([int(x) for i in code for x in re.findall(r"\bUR(\d+)\b", i.text)] or [0])
        while code and code[-1].op in ("NOP", "BRA") and code[-1].target in (None, code[-1].addr): code = code[:-1]
        print("==", re.sub(r"\(anonymous namespace\)::|_INTERNAL_\w+::", "", d)[:130]); print(f"  highest register R{regs}, UR{u}")
        describe(code, "all")
        for s, e in loops(code):
            if e - s + 1 >= least: describe(code[s:e + 1], f"loop {code[s].addr:05x}..{code[e].addr:05x}")
        if dump:
            s, e = (int(x, 16) for x in dump.split(":"))
            for i in code:
                if s <= i.addr <= e: print(f"{i.addr:05x} st{i.stall:2d}{'y' if not i.yld else ' '} wb{i.wb if i.wb != 7 else '-'} rb{i.rb if i.rb != 7 else '-'} wait{i.wait:06b} {i.text}")
if __name__ == "__main__": main()
