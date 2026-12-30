#!/usr/bin/env python3
"""grow.py --model <gguf> [--steps 2000,8000,25000,45000,62000] [--rest 1.2] name=<engine dir>[,VAR=value...] ...

A chat grows to almost 65,536 tokens, with a pause before each message, and other chats take turns. Times to the first word, ms:
  grow N    the chat grows to N tokens, 'rest' seconds after its last answer
  next N    one more short message at once
  away N    a chat of 42 tokens comes 'rest' s later (the state of the long chat has to go away), back N: the long chat comes back
Worst: the longest wait of a short message (next, away, back) that has nothing to read. Python 3.10+, standard library only."""
import argparse, hashlib, http.client, json, os, random, signal, socket, statistics as st, subprocess, time

FLAGS = """-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 --cache-type-k f16 --cache-type-v f16 --jinja --no-webui
--no-chat-input-special --load-mode none --lazy-mode off -ot per_layer_token_embd=CPU --reasoning off --spec-type draft-mtp,ngram-mod
--spec-draft-n-max 2 --spec-draft-n-base 2 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64""".split()

def text(n, seed):
    r = random.Random(seed); return [r.randrange(1000, 90000) for _ in range(n)]

def ask(port, prompt, n):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60); t = time.perf_counter(); first = None; out = []
    c.request("POST", "/completion", json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "ignore_eos": True, "stream": True, "return_tokens": True, "cache_prompt": True}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise SystemExit(f"{r.status} {r.read()[:300]!r}")
    for line in r:
        if line.startswith(b"data: {"):
            d = json.loads(line[6:])
            if d.get("tokens"): first = first or time.perf_counter(); out += d["tokens"]
    c.close(); return ((first or time.perf_counter()) - t)*1000, out

def run(name, folder, env, a, rnd):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    log = f"{a.out}.{name}.{rnd}.log"; f = open(log, "wb"); t0 = time.perf_counter()
    clean = {k: v for k, v in os.environ.items() if not k.startswith("ICEPICK_")}
    p = subprocess.Popen([folder + "/llama-server", "-m", a.model, "--host", "127.0.0.1", "--port", str(port), *a.flags], stdout=f, stderr=f, env={**clean, "LD_LIBRARY_PATH": folder, **env})
    ms, words, names = {}, [], []
    try:
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/health")
                if c.getresponse().status == 200: break
            except OSError: pass
            if p.poll() is not None or time.perf_counter() - t0 > 90: raise SystemExit(f"{name}: no server, see {log}")
            time.sleep(0.02)
        ms["ready"] = (time.perf_counter() - t0)*1000
        def step(key, prompt, n=6):
            t, out = ask(port, prompt, n); words.append(out); names.append(key or "start")
            if key: ms[key] = t
            return prompt + out
        step(None, text(31, 1)); chat = step(None, text(500, 2))
        for i, n in enumerate(a.steps):
            time.sleep(a.rest); chat = step(f"grow {n}", chat + text(n - len(chat) - 120, 10 + i))
            chat = step(f"next {n}", chat + text(12, 30 + i))
            time.sleep(a.rest); step(f"away {n}", text(42, 50 + i))
            chat = step(f"back {n}", chat + text(12, 70 + i))
        # a request that is cancelled while it reads, then the chat goes on
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=0.25)
        try: c.request("POST", "/completion", json.dumps({"prompt": text(20000, 99), "n_predict": 4, "stream": True}), {"Content-Type": "application/json"}); c.getresponse().read(1)
        except OSError: pass
        c.close(); ms["after cancel"], out = ask(port, chat + text(12, 98), 6); words.append(out); names.append("after cancel")
        rss = next((int(l.split()[1])//1024 for l in open(f"/proc/{p.pid}/status") if l.startswith("VmRSS")), 0)
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(20)
        except subprocess.TimeoutExpired: p.kill(); print(f"# {name}: the server did not end within 20 s")
    ms["RSS MiB"] = rss
    with open(a.out + ".words", "a") as f: f.write(json.dumps({"engine": name, "round": rnd, "words": list(zip(names, words))}) + "\n")
    return ms, hashlib.sha256(json.dumps(words).encode()).hexdigest()[:12]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--steps", type=lambda s: [int(x) for x in s.split(",")], default=[2000, 8000, 25000, 45000, 62000])
    ap.add_argument("--rest", type=float, default=1.2); ap.add_argument("--rounds", type=int, default=1); ap.add_argument("--out", default="grow"); ap.add_argument("--mmap", action="store_true", help="for the stand-in"); ap.add_argument("engine", nargs="+")
    a = ap.parse_args(); a.flags = " ".join(FLAGS)
    if a.mmap: a.flags = a.flags.replace("--load-mode none --lazy-mode off", "--load-mode mmap --lazy-mode on")
    a.flags = a.flags.split() + ["-lv", "4"]
    res, texts = {}, {}
    for rnd in range(a.rounds):
        for e in a.engine:
            head, *rest = e.split(","); name, folder = head.split("=", 1); env, key = {}, None
            for x in rest:
                if "=" in x: key, v = x.split("=", 1); env[key] = v
                else: env[key] += "," + x
            ms, h = run(name, os.path.abspath(folder), env, a, rnd); res.setdefault(name, []).append(ms); texts.setdefault(h, set()).add(name)
            print(json.dumps({"engine": name, "round": rnd, "text": h, "ms": {k: round(v, 1) for k, v in ms.items()}}), flush=True)
    keys = list(next(iter(res.values()))[0]); width = max(len(n) for n in res) + 2
    print("\n# median, ms\n" + f"{'':16}" + "".join(f"{n:>{max(width, 9)}}" for n in res))
    for k in keys: print(f"{k:16}" + "".join(f"{st.median(r[k] for r in v):{max(width, 9)}.1f}" for v in res.values()))
    short = [k for k in keys if k.split()[0] in ("next", "away", "back")]
    print(f"{'WORST short':16}" + "".join(f"{max(r[k] for r in v for k in short):{max(width, 9)}.1f}" for v in res.values()))
    print("# TEXT:", "the same everywhere" if len(texts) == 1 else f"DIFFERENT {texts}, the answers are in {a.out}.words")
