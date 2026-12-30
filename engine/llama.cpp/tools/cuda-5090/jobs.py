#!/usr/bin/env python3
"""Count the GPU jobs of one writing step without a GPU.

  python3 jobs.py <engine folder> <first GGUF file> [--off NAMES] [--draft N] [--want N] [--list]

The engine is the normal llama-server with its libraries, but libggml-cuda.so is linked with a stand-in for the CUDA runtime
(tools/xray/stub in the branch xray: link.sh and fakecuda.cpp). The stand-in runs no kernel and writes down every launch, so
names, order and number of the jobs are those of the real code. A model file with only the header (truncate -s to the full
size) is enough. The count for commit 8d6099a is 2,529, the same as measured on an RTX 5090.

  --off    names for ICEPICK_OFF    --draft  guesses per step (2, up to 4)
  --want   exit with 1 if a step has another number of jobs    --list  jobs by kernel
"""
import argparse, collections, json, os, re, socket, subprocess, sys, tempfile, time, urllib.request

VOCAB = 248320
p = argparse.ArgumentParser(usage=__doc__)
p.add_argument("engine"); p.add_argument("model"); p.add_argument("--off", default=""); p.add_argument("--draft", default="2")
p.add_argument("--want", type=int); p.add_argument("--list", action="store_true")
a = p.parse_args()

tmp = tempfile.TemporaryDirectory()
log, out = f"{tmp.name}/cuda.log", f"{tmp.name}/server.log"
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
env = dict(os.environ, FAKECUDA_LOG=log, FAKECUDA_VOCAB=str(VOCAB), FAKECUDA_ACCEPT="100", LD_LIBRARY_PATH=a.engine, ICEPICK_OFF=a.off)
argv = [f"{a.engine}/llama-server", "-m", a.model, "--host", "127.0.0.1", "--port", str(port), *"-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 4 -b 4096 -ub 1024 "
        "--cache-type-k f16 --cache-type-v f16 --jinja --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --reasoning off --spec-type draft-mtp,ngram-mod "
        "--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64".split(), "--spec-draft-n-max", a.draft]
server = subprocess.Popen(argv, env=env, stdout=open(out, "w"), stderr=subprocess.STDOUT)
try:
    end = time.time() + 100
    while True:
        if server.poll() is not None or time.time() > end:
            sys.exit("the server did not start:\n" + open(out).read()[-3000:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1); break
        except OSError:
            time.sleep(0.2)
    body = {"messages": [{"role": "user", "content": "Explain how a bicycle derailleur shifts gears."}], "max_tokens": 60, "temperature": 0, "ignore_eos": True}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(r, timeout=100).read()
finally:
    server.terminate(); server.wait(20)

# K: a launch, cK: a launch in a capture, I and U: the end of a capture, L: the launch of a captured graph, M: a copy
rows = [l.rstrip("\n").split("\t") for l in open(log)]
raw = sorted({r[3] for r in rows if r[1] in ("K", "cK")})
plain = subprocess.run(["c++filt"], input="\n".join(raw), text=True, capture_output=True).stdout.split("\n")
name = {n: re.sub(r"^void |_INTERNAL_\w+::|&|\(.*$", "", d) for n, d in zip(raw, plain)}
graphs, capture, jobs, passes, steps = {}, [], collections.Counter(), [], []
for r in rows:
    if r[1] == "cK": capture.append(name[r[3]])
    elif r[1] in "IU": graphs[r[3]], capture = capture, []
    elif r[1] == "K": jobs[name[r[3]]] += 1
    elif r[1] == "L": jobs.update(graphs[r[3]])
    elif r[1] == "M" and r[3] == "D2H" and int(r[4]) and int(r[4]) % (4*VOCAB) == 0:  # the scores of one pass
        n_rows = int(r[4])//(4*VOCAB)
        passes.append(n_rows)
        if n_rows > 1:  # the main pass ends a step
            steps.append((tuple(passes), jobs)); passes, jobs = [], collections.Counter()
kind = collections.Counter(k for k, _ in steps).most_common(1)[0][0]
same = sorted((c for k, c in steps if k == kind), key=lambda c: c.total())
mid = same[len(same)//2]
print(f"{mid.total()} jobs per step with {kind[-1]} rows (median of {len(same)} steps, {same[0].total()} to {same[-1].total()}), off: {a.off or 'nothing'}")
if a.list:
    for n, c in mid.most_common(): print(f"{c:6d}  {n}")
sys.exit(a.want is not None and any(c.total() != a.want for c in same))
