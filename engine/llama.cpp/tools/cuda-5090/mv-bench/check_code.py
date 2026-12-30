#!/usr/bin/env python3
"""Checks the machine code of the CUDA kernels without a GPU (needs cuobjdump).

    check_code.py <build>/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir [processes, default 4]

1. No kernel touches global memory before its wait for the job before (ACQBULK). Kernels without a wait are listed with
   their names, they must not be launched with ggml_cuda_kernel_launch.
2. mul_mat_vec_q and mul_mat_vec_f request their weights (CCTL.E.PF2) before the wait.
3. The Q4_K and Q5_K expert kernels request all words of a loop iteration at once and do not use the stack.
4. The kernels of qwen4.cu and qwen4-tail.cu that load weights before the wait load exactly these there, and write nothing.
Prints one line for each problem. Exit code 0 means that 1 to 4 hold.
"""
import concurrent.futures, glob, os, re, subprocess, sys

# kernel: loads of weights before the wait, a row of 272 or 176 bytes in pieces of 16, 16 pieces of 5 loads, 8 blocks of 9 ints
EARLY_WEIGHTS = { r"_Z\d+qwen4_hc_up_mixIL9ggml_type8E": 17, r"_Z\d+qwen4_hc_up_mixIL9ggml_type13E": 11, r"_Z\d+qwen4_hc_downILi\dELi2E": 80, r"_Z\d+qwen4_hc_downILi\dELi4E": 160,
                  r"_Z\d+qwen4_hc_down_fewI": 72 }

# kernels whose blocks do different work: the loads of weights before the wait that each part may have
# 1: the 4 weights of a channel, 8: a row of 2048 F32 or BF16 values, 20 and 40: 2 rows of one or two matrices in 2 iterations, 5 pieces each
# None: any number, the loads are in a loop
EARLY_PARTS = { r"_Z\d+qwen4_memory_inI": {1, 20}, r"_Z\d+qwen4_shared_inI": {8, 40}, r"_Z\d+qwen4_look_inI": {8, 20}, r"_Z\d+qwen4_ffn_tail\d": None }

def early_parts(code):
    """the memory operations before the wait of each part of a kernel, parts end at a jump or exit without a condition"""
    parts, part = [], []
    for _, t in code:
        part.append(t)
        if re.match(r"(EXIT|BRA)\b", t):
            parts.append(part)
            part = []
    res = []
    for part in parts + [part]:
        wait = next((i for i, t in enumerate(part) if op(t) == "ACQBULK"), None)
        res.append([op(t) for t in part[:wait] if re.match(r"(LDG|STG|ATOM|LD\.|ST\.|RED)", op(t)) and not re.search(r"\[R1[+\]]", t)] if wait is not None else [])
    return [r for r in res if r]

def kernels(obj):
    text = subprocess.run(["cuobjdump", "-sass", obj], capture_output=True, text=True).stdout
    name, code = None, []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Function : "):
            if name:
                yield name, code
            name, code = line.split()[2], []
        elif line.startswith("/*") and not line.startswith("/* 0x"): # /*0040*/  ACQBULK  ?trans1;  /* 0x... */
            a, _, t = line[2:].partition("*/")
            code.append((int(a, 16), t.partition("/* 0x")[0].strip()))
    if name:
        yield name, code

def op(t):
    return re.match(r"(?:@!?U?P\w+ )?(\S+)", t)[1]

def load_groups(code):
    """for the shortest loop with weight loads: how many loads are requested between two waits for loaded data"""
    best = None
    for a, t in code:
        m = re.search(r"BRA(?:\.\S+)? (?:U?P\d, )?0x([0-9a-f]+)", t)
        if m and int(m[1], 16) < a:
            body = [t for b, t in code if int(m[1], 16) <= b <= a]
            if sum(op(t).startswith("LDG") for t in body) >= 8 and (best is None or len(body) < len(best)):
                best = body
    groups, since, pending = [], 0, set()
    for t in best or []:
        m = re.search(r"&req=\{([0-9,]+)\}", t)
        if m and pending & set(m[1].split(",")):
            pending -= set(m[1].split(","))
            if since:
                groups.append(since)
                since = 0
        if op(t).startswith("LDG"):
            since += 1
            pending |= set(re.findall(r"&wr=0x(\d)", t))
    return groups + [since] if since else groups

def check(obj):
    out, n, nowait = [], 0, set()
    for name, code in kernels(obj):
        n += 1
        touch = [a for a, t in code if re.match(r"(LDG|STG|ATOM|LD\.|ST\.|RED)", op(t)) and not re.search(r"\[R1[+\]]", t)] # R1 is the stack
        wait  = [a for a, t in code if op(t) == "ACQBULK"]
        fetch = [a for a, t in code if op(t).startswith("CCTL") and "PF2" in op(t)]
        if not wait:
            if touch:
                nowait.add(name)
            continue
        known = [n for k, n in EARLY_PARTS.items() if re.match(k, name)]
        early = next((n for k, n in EARLY_WEIGHTS.items() if re.match(k, name)), None)
        if early is not None:
            # the wait in front of the loads is for matrices that a job can write
            ops = [op(t) for a, t in code if a in touch and a < wait[-1]]
            if len(ops) != early or not all(o.startswith("LDG") for o in ops):
                out.append(f"{len(ops)} MEMORY OPERATIONS BEFORE THE WAIT, EXPECTED {early} LOADS {name}")
        elif re.match(r"_Z\d+qwen4_routerI", name):
            # two waits, only one of them is reached: behind the weights, or in front of them with ICEPICK_OFF=router-early
            ops = [op(t) for a, t in code if a in touch and a < wait[-1]]
            if len(wait) != 2 or len(ops) != 4 or not all(o.startswith("LDG") for o in ops):
                out.append(f"MEMORY OPERATIONS BEFORE THE WAIT {len(ops)}, EXPECTED LOADS 4 {name}")
        elif known:
            bad = [p for p in early_parts(code) if (known[0] is not None and len(p) not in known[0]) or not all(o.startswith("LDG") for o in p)]
            if bad:
                out.append(f"MEMORY OPERATIONS BEFORE THE WAIT {[len(p) for p in bad]}, EXPECTED LOADS {known[0]} {name}")
        elif touch and touch[0] < wait[0]:
            out.append(f"MEMORY BEFORE THE WAIT {name}")
        if re.match(r"_Z\d+mul_mat_vec_[qf]I", name) and not (fetch and fetch[0] < wait[0]):
            out.append(f"NO EARLY LOAD {name}")
        if re.match(r"_Z\d+mul_mat_vec_q_moeIL9ggml_type1[23]E.*Lb1EEvP", name):
            g = load_groups(code)
            if len(g) != 1 or any(re.match(r"(ST\.|STL|LDL)", op(t)) for _, t in code):
                out.append(f"EXPERT LOADS IN {len(g)} GROUPS OR STACK {name}")
    return out, n, nowait

if __name__ == "__main__":
    objs = sorted(glob.glob(sys.argv[1] + "/**/*.cu.o", recursive=True), key=lambda f: -os.path.getsize(f))
    with concurrent.futures.ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        res = list(ex.map(check, objs))
    bad = [l for r in res for l in r[0]]
    print("\n".join(bad[:40]))
    names = subprocess.run(["c++filt"], input="\n".join(set().union(*(r[2] for r in res))), capture_output=True, text=True).stdout.splitlines()
    names = {re.split(r"[<(]", n.replace("(anonymous namespace)::", ""))[0].split("::")[-1].split()[-1] for n in names if n and "cub::" not in n}
    print("kernels without a wait that use memory:", " ".join(sorted(names)))
    print(f"{len(objs)} objects, {sum(r[1] for r in res)} kernels, {len(bad)} problems")
    sys.exit(bool(bad) or not objs)
