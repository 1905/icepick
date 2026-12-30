#!/usr/bin/env python3
"""table.py [--place] RAW: us per job of each run next to the baseline (labels that start with "0.1"), equal bits, noise and verdict for each case."""
import collections, re, statistics, sys
rows = collections.OrderedDict()
for l in open(sys.argv[-1]):
    m = re.match(r"(\S+)\s+(.*?)\s+cols\s+(\d+)\s+jobs\s+\d+\s+us/job\s+([\d.]+).*?hash (\w+)", l)
    if m: rows.setdefault((m[2], int(m[3])), collections.OrderedDict())[m[1]] = (float(m[4]), m[5])
runs = list(dict.fromkeys(r for v in rows.values() for r in v)); new = [r for r in runs if not r.startswith("0.1")]
if sys.argv[1] == "--place": # one case at many places: does the place move 0.1, do the switches ("off" and "all", one library) move anything at one place
    print("us per job".ljust(20) + "".join(r.rjust(10) for r in runs) + "   all to off")
    for (name, _), v in rows.items():
        print(name.ljust(20) + "".join(f"{v[r][0]:10.2f}" if r in v else "-".rjust(10) for r in runs) + (f"{100*(v['all'][0]/v['off'][0] - 1):+10.1f} %" if "all" in v and "off" in v else ""))
    for r in runs: us = [v[r][0] for v in rows.values() if r in v]; print(f"PLACE: {r} takes {min(us):.1f} to {max(us):.1f} us, {100*(max(us)/min(us) - 1):.1f} % apart")
    print(f"BITS: {'the same' if len({h for v in rows.values() for _, h in v.values()}) == 1 else 'NOT the same'}")
    sys.exit()
print("us per job".ljust(20) + "0.1".rjust(9) + "noise".rjust(8) + "".join(r.rjust(19) for r in new))
bad, slower, unclear = 0, [], []
for (name, cols), v in rows.items():
    base = [us for r, (us, _) in v.items() if r.startswith("0.1")]; hashes = {h for r, (_, h) in v.items() if r.startswith("0.1")}
    if len(base) < 2: print(name.ljust(20) + "  NO BASELINE, no verdict"); continue
    b, noise = statistics.median(base), 100*(max(base)/min(base) - 1); line = name.ljust(20) + f"{b:9.2f}{noise:6.1f} %"
    if len(hashes) > 1: bad += 1; line += "  0.1 GIVES DIFFERENT BITS"
    for r in new:
        if r not in v: line += "-".rjust(19); continue
        us, h = v[r]; d = 100*(us/b - 1); x = h not in hashes; bad += x; line += f"{us:9.2f} {d:+6.1f}%{' X' if x else '  '}"
        if d > 1: (slower if us > max(base) and d > noise else unclear).append(f"{name}, {cols} rows, {r}: {d:+.1f} %")
    print(line)
print("BITS: the same as 0.1 in all runs" if not bad else f"BITS: {bad} results marked with X are not the ones of 0.1")
for s in slower: print("SLOWER than 0.1: " + s)
for s in unclear: print("UNCLEAR, inside the noise, measure again: " + s)
