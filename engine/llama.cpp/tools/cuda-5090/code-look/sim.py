#!/usr/bin/env python3
"""sim.py: how long does a straight piece of machine code take on a quarter of an SM (sm_120)? A model, not a measurement.

    sim.py FILE.sass[.gz] REGEX --path A:B[,C:D...] [--warps N] [--sm-warps N] [--lat name=clocks,...] [--trace]

N warps go through the path in order. A warp issues an instruction when the stall count of the one before is over, when the results it
waits for (wait mask) are there and when the unit is free. One instruction per clock and quarter. Unit times (clocks per instruction of
32 lanes) and latencies: see UNITS. The load/store unit is shared by the 4 quarters, so its time counts 4 times.
Prints the clocks for the path, and for each unit how long it was busy: the busiest unit is the limit of the code, the rest is waiting.
"""
import re, sys
import look

# unit: (clocks per instruction on a quarter, latency of the result for scoreboards)
# tensor: 16x8x32 INT8 = 4096 products at 256 per clock and quarter. BF16 and FP16 with FP32 sums: 2048 at 64 (GeForce, half speed), with FP16 sums at 128
# int8 rate, half speed and int, i2f, fp rates: NVIDIA whitepaper p. 47 and Best Practices Guide table 5
UNITS = {"tensor8": (16, 30), "tensor8h": (8, 26), "tensor16": (32, 35), "tensor16h": (16, 30), "fp": (1, 4), "i2f": (2, 5), "half": (2, 5), "int": (1, 4), "uniform": (1, 6), "dot": (2, 5),
         "lds": (4, 33), "lds128": (16, 40), "ldsm": (16, 44), "sts": (4, 33), "ldgsts": (16, 40), "ldg": (4, 600), "ldg128": (16, 600), "mufu": (8, 20), "f2i": (64, 80), "cvt": (2, 12),
         "shfl": (4, 24), "local": (4, 33), "none": (0, 4)}

def unit(i):
    o, f = i.op, i.full
    if o in ("IMMA",): return "tensor8h" if "16816" in f else "tensor8"
    if o in ("HMMA", "BMMA", "FMMA"): return "tensor16h" if f.startswith("HMMA.16816.F16") else "tensor16"
    if o in ("LDS",): return "lds128" if ".128" in f else "lds"
    if o in ("LDSM", "LDSMT"): return "ldsm"
    if o == "STS": return "sts"
    if o in ("LDL", "STL"): return "local"
    if o == "LDGSTS": return "ldgsts"
    if o in ("LDG", "STG"): return "ldg128" if ".128" in f else "ldg"
    if o in ("I2F", "I2FP"): return "i2f"
    if o in ("F2I", "FRND"): return "f2i"
    if o in ("F2F",) or o.startswith("F2FP"): return "cvt"
    if o == "MUFU": return "mufu"
    if o == "SHFL": return "shfl"
    if re.match(r"^(FMUL|FADD|FFMA|FMNMX|FSEL|FSETP|FCMP|HADD2|HFMA2|HMUL2|BFMA)", o): return "fp"
    if o in ("IMAD", "SHF", "LOP3", "SHL", "SHR", "BMSK", "SGXT", "FLO", "POPC") or o.startswith("VIDP"): return "half"
    if o.startswith("U"): return "uniform"
    if o in ("BAR", "DEPBAR", "BRA", "BSSY", "BSYNC", "NOP", "WARPSYNC", "EXIT"): return "none"
    return "int"

def run(code, warps, lat={}, trace=False, offset=0):
    units = dict(UNITS); units.update(lat)
    pc, ready, sb = [0]*warps, [offset*w for w in range(warps)], [[0]*8 for _ in range(warps)]
    free, busy, t, last = {}, {}, 0, 0
    wait = {"scoreboard": 0, "unit": 0}
    pipe = {"fp": "alu", "i2f": "alu", "tensor8": "mma", "tensor8h": "mma", "local": "lsu", "tensor16": "mma", "tensor16h": "mma", "lds": "lsu", "lds128": "lsu", "ldsm": "lsu", "sts": "lsu", "ldgsts": "lsu", "ldg": "lsu", "ldg128": "lsu", "shfl": "lsu",
            "int": "int", "half": "int", "f2i": "f2i", "cvt": "int", "mufu": "mufu", "uniform": "uni", "dot": "int"}
    issued, turn = 0, 0
    while any(p < len(code) for p in pc):
        best = None
        for k in range(warps):
            w = (turn + k) % warps
            if pc[w] >= len(code): continue
            i = code[pc[w]]
            at = ready[w]
            for b in range(6):
                if i.wait >> b & 1: at = max(at, sb[w][b])
            p = pipe.get(unit(i))
            if p: at = max(at, free.get(p, 0) - (8 if p == "lsu" else 0)) # the load/store unit has a short queue
            if best is None or at < best[0]: best = (at, w)
            if at <= t: break
        at, w = best
        t = max(t, at)
        i = code[pc[w]]; u = unit(i); n, l = units[u]
        p = pipe.get(u)
        if p:
            start = max(t, free.get(p, 0)); free[p] = start + n; busy[p] = busy.get(p, 0) + n
        else: start = t
        for b in (i.wb, i.rb):
            if b < 6: sb[w][b] = max(sb[w][b], start + (l if b == i.wb else n + 4))
        if trace: print(t, w, hex(i.addr), i.text[:60])
        ready[w] = t + max(i.stall, 1); pc[w] += 1; issued += 1; t += 1; last = max(last, t)
        turn = w
    return max(max(ready), last), issued, busy

def main():
    a = sys.argv[1:]
    get = lambda n, d: a[a.index(n) + 1] if n in a else d
    funcs = look.parse(a[0]); names = list(funcs)
    for name, d in zip(names, look.demangle(names)):
        if not re.search(a[1], d): continue
        code = funcs[name]; path = []
        for part in get("--path", "0:fffff").split(","):
            s, e = (int(x, 16) for x in part.split(":")); path += [i for i in code if s <= i.addr <= e]
        lat = {}
        for x in filter(None, get("--lat", "").split(",")):
            k, v = x.split("="); lat[k] = tuple(int(y) for y in v.split("/"))
        for n in [int(x) for x in get("--warps", "1,2").split(",")]:
            clocks, issued, busy = run(path, n, lat, "--trace" in a)
            print(f"{d[:60]} {n} warps on a quarter: {clocks} clocks, {issued} instructions, busy: " + ", ".join(f"{k} {v}" for k, v in sorted(busy.items(), key=lambda x: -x[1])))
if __name__ == "__main__": main()
