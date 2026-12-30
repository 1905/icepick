#!/usr/bin/env python3
"""The kernels that the engine uses, in the order of their first use, for ggml/src/ggml-cuda/qwen4-kernels.inc.

  first-kernels.py run <engine dir> <model.gguf> <out dir> 31+40 A9000+16 B42+8 A10+16 ...
      starts the server and sends one prompt for each a+b: a tokens to read, b to write. A letter in front: the next turn of that chat
  first-kernels.py merge <out dir>... > ggml/src/ggml-cuda/qwen4-kernels.inc

The engine must write one line for each kernel that it launches, with the mangled name in it, to the file in FAKECUDA_LOG. The
stand-in for the CUDA runtime that the engine is linked with for tests without a GPU does that (it is not in this repository).
On a real GPU the engine says at its end which kernels were missing in the list: "icepick: kernel-ahead: used later: <name>".
"""
import json, os, re, socket, subprocess, sys, time, urllib.request

FLAGS = """-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 --cache-type-k f16 --cache-type-v f16 --jinja --no-webui
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --no-chat-input-special --reasoning off --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4
--spec-draft-n-base 2 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64""".split()


def plain(name):
    """without the length and the hash of the file, as plain_name() in kernel-ahead.cu"""
    while m := re.search(r"(\d+)(_INTERNAL_)", name):
        name = name[:m.start()] + "@" + name[m.start(2) + int(m[1]):]
    return name


def run(engine, model, out, texts):
    os.makedirs(out, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log, url = f"{out}/cuda.log", f"http://127.0.0.1:{port}"
    env = dict(os.environ, FAKECUDA_VOCAB="248320", FAKECUDA_LOG=log, LD_LIBRARY_PATH=engine)
    with open(f"{out}/server.log", "w") as f:
        server = subprocess.Popen([f"{engine}/llama-server", "-m", model, "--host", "127.0.0.1", "--port", str(port), *FLAGS], env=env, stdout=f, stderr=subprocess.STDOUT)
    marks, chats = [], {}
    try:
        end = time.time() + 60
        while True:
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except OSError:
                if server.poll() is not None or time.time() > end:
                    sys.exit("the server did not start:\n" + open(f"{out}/server.log").read()[-2000:])
                time.sleep(0.1)
        for k, text in enumerate(["ready", *texts]):
            if text != "ready":
                chat, n, n_predict = re.fullmatch(r"([A-Z]?)(\d+)\+(\d+)", text).groups()
                prompt = (chats.get(chat, []) if chat else []) + [1000 + (i*7919 + k*104729) % 90000 for i in range(int(n))]
                body = {"prompt": prompt, "n_predict": int(n_predict), "temperature": 0, "ignore_eos": True, "return_tokens": True}
                request = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
                chats[chat] = prompt + json.load(urllib.request.urlopen(request, timeout=60))["tokens"]
            time.sleep(0.2)
            marks.append((text, os.path.getsize(log)))
    finally:
        server.terminate()
        server.wait(20)
    data, seen, at = open(log, "rb").read(), {}, 0
    for text, end in marks:
        names = [plain(m.decode()) for m in re.findall(rb"\t(_Z\w+)", data[at:end])]
        new = [n for n in dict.fromkeys(names) if n not in seen]
        seen.update((n, text) for n in new)
        print(f"{text:10s} {len(set(names)):4d} kernels, {len(new):3d} for the first time")
        at = end
    json.dump(seen, open(f"{out}/seen.json", "w"), indent=0)


if len(sys.argv) > 5 and sys.argv[1] == "run":
    run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
elif len(sys.argv) > 2 and sys.argv[1] == "merge":
    for name in dict.fromkeys(n for d in sys.argv[2:] for n in json.load(open(f"{d}/seen.json"))):
        print(f'"{name}",')
else:
    sys.exit(__doc__)
