#!/usr/bin/env python3
"""The two waits that a user feels, for several engines on one RTX 5090: the first answer after a start, and the change between
two chats. Python 3.10+, standard library only. About 15 seconds for each engine and round.

  python3 first-answer.py --model /models/<first shard>.gguf --rounds 3 new=/bench/n-first old=/bench/n-first,ICEPICK_OFF=kernel-ahead,state-ahead

An engine is name=folder or name=folder,VAR=value,... A part without "=" belongs to the value before it. All engines get the same
texts, in a random order in each round. Times run from the request to the first word, in ms:
  ready       from the start of the program until /health answers (the weights must be in the page cache: the first start does not count)
  first 31    the first request of all, 31 tokens. first 93, first 1121: the first ones of these sizes
  away        a chat of 24,731 tokens was answered 2.5 s ago, now a text of 42 tokens comes
  back        the long chat comes back with 10 more tokens
  away now    as away, but right after the answer, as an agent does it. back now: the same way back
The last line says whether all engines wrote the same text.
"""
import argparse, hashlib, http.client, json, os, random, re, signal, socket, statistics, subprocess, sys, tempfile, time

FLAGS = """-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 --cache-type-k f16 --cache-type-v f16 --jinja --no-webui
--no-chat-input-special --load-mode none --lazy-mode off -ot per_layer_token_embd=CPU --reasoning off --spec-type draft-mtp,ngram-mod
--spec-draft-n-max 4 --spec-draft-n-base 2 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 -lv 4""".split()


def text(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 90000) for _ in range(n)]


def ask(port, prompt, n_predict):
    """time to the first word in ms, all tokens"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    t0, first, tokens = time.perf_counter(), None, []
    c.request("POST", "/completion", json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0, "ignore_eos": True, "stream": True,
                                                 "return_tokens": True, "cache_prompt": True}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{r.status} {r.read()[:200]!r}")
    for line in r:
        if line.startswith(b"data: {"):
            d = json.loads(line[6:])
            if d.get("tokens"):
                first = first or time.perf_counter()
                tokens += d["tokens"]
    c.close()
    return ((first or time.perf_counter()) - t0)*1000, tokens


def run(folder, env, model):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ICEPICK_")} | {"LD_LIBRARY_PATH": folder} | env
    ms, words = {}, []
    with tempfile.TemporaryFile("w+") as log:
        t0 = time.perf_counter()
        server = subprocess.Popen([f"{folder}/llama-server", "-m", model, "--host", "127.0.0.1", "--port", str(port), *FLAGS], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                if server.poll() is not None or time.perf_counter() - t0 > 90:
                    log.seek(0)
                    raise RuntimeError("the server did not start: " + log.read()[-1500:])
                time.sleep(0.01)
            ms["ready"] = (time.perf_counter() - t0)*1000

            def step(name, prompt, n_predict=8):
                t, tokens = ask(port, prompt, n_predict)
                if name:
                    ms[name] = t
                words.append(tokens)
                return prompt + tokens

            step("first 31", text(31, 1), 24)
            step("first 93", text(93, 2))
            step("first 1121", text(1121, 3))
            chat = step(None, text(24731, 4), 16)
            time.sleep(2.5)
            step("away", text(42, 5))
            time.sleep(2.5)
            chat = step("back", chat + text(10, 6), 16)
            other = step("away now", text(42, 7))
            chat = step("back now", chat + text(10, 8), 16)
            step(None, other + text(5, 9))
        finally:
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
                print("# the server did not end within 20 s")
        log.seek(0)
        notes = sorted({re.sub(r"^\S+ \S ", "", l.strip()) for l in log if "kernel-ahead" in l})
    return ms, hashlib.sha256(json.dumps(words).encode()).hexdigest()[:12], notes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("engines", nargs="+")
    a = p.parse_args()
    engines = {}
    for e in a.engines:
        head, *rest = e.split(",")
        name, folder = head.split("=", 1)
        env = {}
        for part in rest:
            if "=" in part:
                last, env_value = part.split("=", 1)
                env[last] = env_value
            else:
                env[last] += "," + part
        engines[name] = (os.path.abspath(folder), env)

    rng, results, texts = random.Random(5), {n: [] for n in engines}, {}
    first = next(iter(engines.values()))
    run(first[0], first[1], a.model)  # the files into the page cache
    for r in range(a.rounds):
        for name in rng.sample(list(engines), len(engines)):
            ms, words, notes = run(*engines[name], a.model)
            results[name].append(ms)
            texts.setdefault(words, set()).add(name)
            print(json.dumps({"round": r, "engine": name, "text": words, "ms": {k: round(v, 1) for k, v in ms.items()}, "notes": notes}), flush=True)
    keys = list(next(iter(results.values()))[0])
    print("# median, ms".ljust(14) + "".join(f"{k:>12s}" for k in keys))
    for name, runs in results.items():
        print(name.ljust(14) + "".join(f"{statistics.median(x[k] for x in runs):12.1f}" for k in keys))
    print("# TEXT: the same everywhere" if len(texts) == 1 else f"# TEXT: DIFFERENT {texts}")
    return len(texts) != 1


if __name__ == "__main__":
    sys.exit(main())
