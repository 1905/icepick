#!/usr/bin/env python3
"""follow-up.py --model <gguf> [--rounds 2] [--pause 0,1.5] name=<engine dir>[,VAR=value...] ...: the first word of short follow-up messages.

One conversation with fixed texts, as an agent sends it: 3,400 tokens, then eleven requests that add 30 to 250 tokens, then 5,200 more.
Every answer is one token. The next request leaves the moment the answer is there, or after a pause. The wall time of each request is split:
  prompt  what the engine counts as reading
  save    the slot is chosen, until the task starts (the state of another chat is saved here)
  wait    all the rest: HTTP, template, tokens, and the time until the server takes the task
The table shows medians of requests 2 to 11. OLD=1 behind an engine: the flags of before the night (8d6099a0d does not know the new ones).
Python 3.10+, standard library only."""
import argparse, hashlib, http.client, json, os, random, re, signal, socket, statistics as st, subprocess, time

FLAGS = """-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 --cache-type-k f16 --cache-type-v f16 --jinja --no-webui
--no-chat-input-special --load-mode none --lazy-mode off -ot per_layer_token_embd=CPU --reasoning off --spec-type draft-mtp,ngram-mod
--spec-draft-n-max 4 --spec-draft-n-base 2 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64""".split()
WORDS = """time year people way day man thing woman life child world school state family student group country problem hand part place case week
company system program question work government number night point home water room mother area money story fact month lot right study book eye""".split()
NEW = [3300, 210, 30, 130, 45, 235, 20, 65, 25, 140, 30, 5180]  # words that each request adds


def chat(seed):
    rng, msgs, ends = random.Random(seed), [{"role": "system", "content": "You are a coding agent."}], []
    for i, n in enumerate(NEW):
        msgs.append({"role": "user", "content": " ".join(rng.choice(WORDS) for _ in range(n))}); ends.append(len(msgs))
        msgs.append({"role": "assistant", "content": f"Step {i} is done."})
    return [msgs[:e] for e in ends]


def ask(port, messages, n=1):
    body = json.dumps({"messages": messages, "max_tokens": n, "temperature": 0}).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    t = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read()); t = (time.perf_counter() - t)*1000
    c.close()
    return t, r["timings"], r["choices"][0]["message"].get("content") or ""


def stamp(line):
    m = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+) ", line)
    return int(m[1])*60000 + int(m[2])*1000 + int(m[3]) + int(m[4])/1000 if m else None


def saves(path):
    out, chosen = [], None
    for line in open(path, errors="replace"):
        if "selected slot" in line: chosen = stamp(line)
        elif "launch_slot_" in line and chosen is not None: out.append(stamp(line) - chosen)
    return out


def run(engine, folder, env, a, rnd):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    log = f"{a.out}.{engine}.{rnd}.log"
    flags, env = a.flags, dict(env)
    if env.pop("OLD", None):
        flags = " ".join(flags).replace("--no-chat-input-special ", "").replace("--spec-draft-n-max 4 --spec-draft-n-base 2", "--spec-draft-n-max 2").split()
    clean = {k: v for k, v in os.environ.items() if k not in ("ICEPICK_OFF", "ICEPICK_ON")}
    t0, f = time.perf_counter(), open(log, "wb")
    p = subprocess.Popen([folder + "/llama-server", "-m", a.model, "--host", "127.0.0.1", "--port", str(port), *flags], stdout=f, stderr=f, env={**clean, "LD_LIBRARY_PATH": folder, **env})
    rows, text = [], hashlib.sha256()
    try:
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/health")
                if c.getresponse().status == 200: break
            except OSError: pass
            if p.poll() is not None or time.perf_counter() - t0 > 90: raise SystemExit(f"{engine}: no server, see {log}")
            time.sleep(0.02)
        ready = time.perf_counter() - t0
        if "no usable GPU found" in open(log, errors="replace").read(): raise SystemExit(f"{engine}: the engine does not see the GPU, see {log}")
        ask(port, [{"role": "user", "content": "Say yes."}], 8)
        for pause in a.pause:
            for i, msgs in enumerate(chat(f"{rnd}/{pause}")):
                time.sleep(pause)
                wall, t, out = ask(port, msgs); text.update(out.encode())
                rows.append({"engine": engine, "round": rnd, "pause": pause, "request": i + 1, "wall": wall, "prompt": t["prompt_ms"], "new": t["prompt_n"], "cached": t["cache_n"]})
        rss = next((int(l.split()[1])//1024 for l in open(f"/proc/{p.pid}/status") if l.startswith("VmRSS")), 0)
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(20)
        except subprocess.TimeoutExpired: p.kill()
    for r, s in zip(rows, saves(log)[1:]): r["save"] = s; r["wait"] = r["wall"] - r["prompt"] - s
    with open(a.out, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"{engine:16} round {rnd}: ready {ready:5.1f} s, RSS {rss} MiB, text {text.hexdigest()[:10]}", flush=True)
    return rows, text.hexdigest(), ready


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--rounds", type=int, default=2); p.add_argument("--out", default="follow-up.jsonl")
    p.add_argument("--pause", type=lambda s: [float(x) for x in s.split(",")], default=[0.0]); p.add_argument("--limit", type=float, default=420); p.add_argument("--mmap", action="store_true", help="for the stand-in"); p.add_argument("--verbose", action="store_true", help="-lv 4"); p.add_argument("engine", nargs="+")
    a = p.parse_args(); a.t0 = time.time(); a.flags = " ".join(FLAGS)
    if a.mmap: a.flags = a.flags.replace("--load-mode none --lazy-mode off", "--load-mode mmap --lazy-mode on")
    a.flags = a.flags.split() + ["-lv", "4"]*a.verbose
    engines = []
    for e in a.engine:
        head, *rest = e.split(","); name, folder = head.split("=", 1); env, key = {}, None
        for x in rest:
            if "=" in x: key, v = x.split("=", 1); env[key] = v
            else: env[key] += "," + x
        engines.append((name, os.path.abspath(folder), env))
    rows, texts, order = [], {}, random.Random(3)
    for rnd in range(a.rounds):
        order.shuffle(engines)
        for name, folder, env in engines:
            if time.time() - a.t0 > a.limit: print("time is up"); break
            r, h, _ = run(name, folder, env, a, rnd); rows += r; texts.setdefault(rnd, {})[name] = h
    names = [e.split("=", 1)[0] for e in a.engine]
    for pause in a.pause:
        print(f"\n# median, ms, {pause} s between answer and next request\n{'engine':16} {'wall':>7} {'prompt':>7} {'save':>7} {'wait':>7}   {'2-11 sum':>8} {'first':>7} {'last':>7}")
        for n in names:
            x = [r for r in rows if r["engine"] == n and r["pause"] == pause]; mid = [r for r in x if 2 <= r["request"] <= 11]
            if not mid: continue
            med = lambda k, v=mid: st.median(r[k] for r in v)
            print(f"{n:16} {med('wall'):7.1f} {med('prompt'):7.1f} {med('save'):7.1f} {med('wait'):7.1f}   {sum(r['wall'] for r in mid)/len({r['round'] for r in mid}):8.0f} "
                  f"{med('wall', [r for r in x if r['request'] == 1]):7.1f} {med('wall', [r for r in x if r['request'] == 12]):7.1f}")
    print("# TEXT:", "the same everywhere" if all(len(set(t.values())) == 1 for t in texts.values()) else f"DIFFERENT {texts}")
