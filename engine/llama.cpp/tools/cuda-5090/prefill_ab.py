#!/usr/bin/env python3
"""Compare the prompt reading speed of two engine builds on one RTX 5090. Python 3.8+, stdlib only.

  python3 prefill_ab.py --model /models/<first shard>.gguf --main /bench/next-8d6099a --branch /bench/<branch bundle>

--main and --branch are directories with llama-server and its libraries. Both run with the shipped flags, one after
the other in the order main, branch, branch, main, main, branch: three rounds with four model loads. A round reads
prompts of 1,000, 8,000, 25,000 and 50,000 tokens without the prompt cache and generates 200 tokens once.

Prints prompt_ms per size, the difference per round, and whether the first token, its 10 best log probabilities, the
generated text and the number of accepted drafts are the same. All rows go to --out.

--branch-flags adds or replaces flags of one engine, for example the new guessing depth:
  --branch-flags="--spec-draft-n-max 4 --spec-draft-n-base 2"
Other guesses give other batch sizes and so can change the text. With different flags the text and the drafts are
printed, but only the first token and its log probabilities decide the result.

--main-env and --branch-env set environment variables of one engine, so that one bundle can be compared with itself:
  --main /bench/x --branch /bench/x --main-env ICEPICK_OFF=prompt-ahead,q8-ring

Exit code: 0 same results, 1 different results, 2 no difference so far, but not everything was compared (an error,
missing log probabilities, or --budget seconds are used up).
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import time

SIZES = [1000, 8000, 25000, 50000]
PLAN = [("main", [1]), ("branch", [1, 2]), ("main", [2, 3]), ("branch", [3])]  # one entry per model load
N_TOP = 10
N_GEN = 200

# LlamaArgs::to_args() and Spec::args() in crates/icepick-agent/src/process.rs of the icepick repository
FLAGS = """-ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 --cache-type-k f16 --cache-type-v f16
--jinja --metrics --no-webui --load-mode none --lazy-mode off -ot per_layer_token_embd=CPU
--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2
--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64""".split()

WORDS = """account adapter address agent align amount archive array assert attach author backup balance banner barrier batch
binary border branch bridge browser bucket budget buffer build bundle button cable cache call camera cancel canvas carrier
catalog channel chapter charge check choice circle client clock cloud cluster code color column command compare compass
config contract copy corner counter cover crate credit cursor cycle database daylight deadline decimal default degree delay
delete depth desktop device digest direct disk doctor domain double draft drawer driver editor effect element empty engine
entry error event exact example export factor failure feature field figure filter finger flag flight folder format forest
frame friend function future garden gateway gather general glass global grammar graph group guard handle harbor header
heavy height helper hidden history hollow hotel image import index input inside island item journal junction kernel key
kitchen label ladder language laptop large layer ledger length letter level library limit linear list local lock logic
machine magnet manual margin market master matrix measure member memory message method middle minute mirror mobile model
module moment monitor morning motion mountain museum native network neutral nothing notice number object office offset
option orange order origin outer output owner packet page panel paper parent partial passage patch pattern payment pencil
people period phone picture pipeline planet plastic pocket point policy portal position power prefix price printer private
problem process product profile program project prompt proof public purple quality quarter query queue radio random range
rapid reader reason record region release remote repair report request reserve result return river robot rocket rolling
route runner sample saving scale schema scope screen script season second section select sensor series server session
shadow shape shelter signal silver simple single slot socket source space special spread square stage standard station
status storage stream string student summer supply surface switch symbol system table target task temple tensor terminal
thread ticket timer token total tower track traffic transfer travel tunnel update upload user value vector vendor version
vessel view village visitor volume wallet warning water weather weight window winter worker writer yellow zone""".split()


def make_text(seed, n_chars):
    """Text without repeated passages: sentences, code lines and numbers from a fixed random generator."""
    rng = random.Random(seed)

    def pick(items):
        return items[int(rng.random() * len(items))]

    out = []
    size = 0
    while size < n_chars:
        kind = rng.random()
        w = [pick(WORDS) for _ in range(6 + int(rng.random() * 12))]
        num = int(rng.random() * 100000)
        if kind < 0.6:
            line = "%s %s, %s %d %s." % (w[0].capitalize(), " ".join(w[1:4]), " ".join(w[4:-1]), num, w[-1])
        elif kind < 0.8:
            line = "    let %s_%s = %s.%s(%d, \"%s-%s\")?;" % (w[0], w[1], w[2], w[3], num, w[4], w[5])
        elif kind < 0.9:
            line = "fn %s_%s(%s: u32, %s: &str) -> Result<%s> {" % (w[0], w[1], w[2], w[3], w[4].capitalize())
        else:
            line = "%s/%s/%s.rs:%d: %s: %s" % (w[0], w[1], w[2], num % 900 + 1, w[3], " ".join(w[4:]))
        out.append(line)
        size += len(line) + 1
    return "\n".join(out)


class Stop(Exception):
    pass


def with_flags(flags, more):
    """flags with those of `more` added, a flag that is already there gets the new values"""
    def groups(items):
        out = []
        for x in items:
            if x.startswith("-") and not x[1:2].isdigit():
                out.append([x])
            elif out:
                out[-1].append(x)
            else:
                raise SystemExit("flags must start with a flag name: " + " ".join(items))
        return out

    new = groups(more)
    names = {g[0] for g in new}
    return [x for g in groups(flags) if g[0] not in names for x in g] + [x for g in new for x in g]


class Server:
    def __init__(self, name, directory, model, flags, deadline, log_dir, more_env=()):
        self.name, self.deadline = name, deadline
        self.log = os.path.join(log_dir, "prefill-%s-%d.log" % (name, int(time.time())))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        directory = os.path.abspath(directory)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_")) and k != "LD_LIBRARY_PATH"}
        env["LD_LIBRARY_PATH"] = directory
        env.update(e.split("=", 1) for e in more_env)
        cmd = [os.path.join(directory, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(self.port)]
        t0 = time.monotonic()
        with open(self.log, "wb") as f:
            try:
                self.proc = subprocess.Popen(cmd + flags, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f)
            except OSError as e:
                raise Stop("%s: cannot start %s: %s" % (name, cmd[0], e.strerror))
        try:
            while True:
                if self.proc.poll() is not None:
                    raise Stop("%s: llama-server ended with code %s while loading, see %s" % (name, self.proc.returncode, self.log))
                try:
                    if self.request("GET", "/health", None, 2)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
        except BaseException:
            self.stop()
            raise
        self.load_s = time.monotonic() - t0

    def request(self, method, path, body, timeout=None):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise Stop("the time budget is used up")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=min(left, timeout or left))
        try:
            conn.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def post(self, path, body):
        try:
            status, data = self.request("POST", path, body)
        except (OSError, http.client.HTTPException) as e:
            left = self.deadline - time.monotonic()
            raise Stop("the time budget is used up" if left <= 0.5 else "%s: %s failed: %r, see %s" % (self.name, path, e, self.log))
        if status != 200:
            raise Stop("%s: %s returned %d: %s" % (self.name, path, status, data[:300]))
        return json.loads(data)

    def complete(self, tokens, n_predict, n_probs=0):
        t0 = time.monotonic()
        r = self.post("/completion", {"prompt": tokens, "n_predict": n_predict, "temperature": 0, "cache_prompt": False,
                                      "n_probs": n_probs, "ignore_eos": True, "return_tokens": True})
        r["wall_ms"] = (time.monotonic() - t0) * 1000
        if r["timings"]["prompt_n"] != len(tokens):
            raise Stop("%s: read %s of %d prompt tokens" % (self.name, r["timings"]["prompt_n"], len(tokens)))
        return r

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def gpu(fields):
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10).stdout.decode().strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def make_prompts(server, sizes):
    prompts = {}
    for i, n in enumerate(sizes + [1500, 2000]):  # the last two: warm-up and generation
        tokens = []
        chars = n * 6
        while len(tokens) < n:
            tokens = server.post("/tokenize", {"content": make_text(1000 + i, chars), "add_special": False})["tokens"]
            chars *= 2
        prompts[i] = tokens[:n]
    return prompts


def run_round(server, prompts, sizes, rnd, first, rows):
    order = list(range(len(sizes)))
    order = order[rnd % len(order):] + order[:rnd % len(order)]
    for i in order:
        r = server.complete(prompts[i], 1, N_TOP)
        # the server leaves the log probabilities out if the token is only a part of a character: top is None then
        p = (r.get("completion_probabilities") or [{}])[0]
        rows.append({"engine": server.name, "round": rnd, "n": sizes[i], "prompt_ms": r["timings"]["prompt_ms"],
                     "wall_ms": r["wall_ms"], "token": r["tokens"][0],
                     "top": [[t["id"], t["logprob"]] for t in p.get("top_logprobs", [])] or None})
    r = server.complete(prompts[len(sizes) + 1], N_GEN)
    t = r["timings"]
    # the n-gram table remembers the text of the first round of a process, so the second one has other drafts
    rows.append({"engine": server.name, "round": rnd, "first": first, "gen_ms": t["predicted_ms"], "gen_n": t["predicted_n"],
                 "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                 "text": hashlib.sha256(json.dumps(r["tokens"]).encode()).hexdigest()[:16]})


def diff_top(a, b):
    """largest difference of a log probability, None if another token is in the list"""
    da, db = dict(map(tuple, a)), dict(map(tuple, b))
    if set(da) != set(db):
        return None
    return max(abs(da[k] - db[k]) for k in da)


def report(rows, sizes, same_flags):
    same = compared = True
    print("\n%8s %11s %11s %9s   %-26s %s" % ("tokens", "main ms", "branch ms", "faster", "per round", "first token"))
    for n in sizes:
        by = {e: {r["round"]: r for r in rows if r.get("n") == n and r["engine"] == e} for e in ("main", "branch")}
        both = sorted(set(by["main"]) & set(by["branch"]))
        if not both:
            print("%8d  no round with both engines" % n)
            compared = False
            continue
        med = {e: statistics.median(r["prompt_ms"] for r in by[e].values()) for e in by}
        pair = ["%+.1f %%" % (100 * (by["main"][k]["prompt_ms"] / by["branch"][k]["prompt_ms"] - 1)) for k in both]
        ref = by["main"][both[0]]
        worst, note, missing = 0.0, "same", False
        for e in ("branch", "main"):  # main against main shows the noise
            for r in by[e].values():
                if r["token"] != ref["token"]:
                    note = "%s: OTHER TOKEN in round %d" % (e, r["round"])
                    continue
                if ref["top"] is None or r["top"] is None:
                    missing = True
                    continue
                d = diff_top(ref["top"], r["top"])
                if d is None:
                    note = "%s: other top %d in round %d" % (e, N_TOP, r["round"])
                else:
                    worst = max(worst, d)
        if note == "same" and worst > 0:
            note = "same token, log probabilities differ by up to %.2g" % worst
        same = same and note == "same"
        if missing:
            compared = False
            note = "INCOMPLETE: no log probabilities" if note == "same" else note + ", log probabilities missing"
        print("%8d %11.1f %11.1f %+8.1f%%   %-26s %s" % (n, med["main"], med["branch"], 100 * (med["main"] / med["branch"] - 1),
                                                       " ".join(pair), note))
    gen = [r for r in rows if "gen_ms" in r]
    for e in ("main", "branch"):
        g = [r for r in gen if r["engine"] == e]
        if g:
            print("%-6s generates %d tokens: %s tokens/s, drafts accepted %s, text %s" % (e, N_GEN,
                  " ".join("%.0f" % (1000 * r["gen_n"] / r["gen_ms"]) for r in g),
                  " ".join("%s/%s" % (r["draft_n_accepted"], r["draft_n"]) for r in g), " ".join(sorted({r["text"] for r in g}))))
    if not same_flags:
        print("text and drafts are not compared, the engines have different flags")
        return same, compared
    if len({r["text"] for r in gen}) > 1:
        print("OTHER TEXT: the generated text is not the same in all rounds")
        same = False
    if any(len({(r["draft_n"], r["draft_n_accepted"]) for r in gen if r["first"] == first}) > 1 for first in (True, False)):
        print("OTHER DRAFTS: compare the first round of each process with the first one, and the second with the second")
        same = False
    return same, compared


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--out", default="prefill_ab.json")
    ap.add_argument("--budget", type=float, default=290, help="seconds for everything")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--extra", default="", help="llama-server flags to add or replace for both engines")
    ap.add_argument("--main-flags", default="", help="the same for main only")
    ap.add_argument("--branch-flags", default="", help="the same for branch only")
    ap.add_argument("--main-env", action="append", default=[], metavar="NAME=VALUE", help="environment variable for main only, can be repeated")
    ap.add_argument("--branch-env", action="append", default=[], metavar="NAME=VALUE", help="the same for branch only")
    args = ap.parse_args()

    t0 = time.monotonic()
    deadline = t0 + args.budget
    log_dir = os.path.dirname(os.path.abspath(args.out))
    flags = {e: with_flags(with_flags(FLAGS, args.extra.split()), getattr(args, e + "_flags").split()) for e in ("main", "branch")}
    info = {"gpu": gpu("name,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.max"), "flags": flags,
            "env": {"main": args.main_env, "branch": args.branch_env},
            "main": os.path.abspath(args.main), "branch": os.path.abspath(args.branch)}
    print(info["gpu"] or "no nvidia-smi")
    for name in ("main", "branch"):
        if getattr(args, name + "_env"):
            print("%s with %s" % (name, " ".join(getattr(args, name + "_env"))))
    if flags["main"] != flags["branch"]:
        print("main:   %s\nbranch: %s" % (args.main_flags or "shipped flags", args.branch_flags or "shipped flags"))
    rows, loads, prompts, error, server = [], [], None, None, None
    try:
        for name, rounds in PLAN:
            server = Server(name, getattr(args, name), args.model, flags[name], deadline, log_dir, getattr(args, name + "_env"))
            loads.append(round(server.load_s, 1))
            if prompts is None:
                prompts = make_prompts(server, args.sizes)
            server.complete(prompts[len(args.sizes)], 32)  # the first request loads the CUDA kernels
            for rnd in rounds:
                run_round(server, prompts, args.sizes, rnd, rnd == rounds[0], rows)
                print("%5.0f s  %s round %d: %s ms  %s" % (time.monotonic() - t0, name, rnd,
                      " ".join("%.0f" % r["prompt_ms"] for r in sorted((r for r in rows if r["engine"] == name and
                               r["round"] == rnd and "n" in r), key=lambda r: r["n"])),
                      gpu("clocks.sm,temperature.gpu,clocks_throttle_reasons.active")), flush=True)
            server.stop()
            server = None
    except Stop as e:
        error = str(e)
    finally:
        if server is not None:
            server.stop()
        with open(args.out, "w") as f:
            json.dump({"info": info, "load_s": loads, "error": error, "rows": rows}, f, indent=1)

    same, compared = report(rows, args.sizes, flags["main"] == flags["branch"]) if rows else (False, False)
    print("%s, %.0f s, model loads %s s, rows in %s" % ("NOT FINISHED: " + error if error else "finished", time.monotonic() - t0,
                                                      " ".join(map(str, loads)), args.out))
    print("RESULT: " + ("DIFFERENT results" if rows and not same else "INCOMPLETE, no difference in what was compared"
                          if not compared or error else "same results"))
    return 1 if rows and not same else 0 if compared and not error else 2


if __name__ == "__main__":
    sys.exit(main())
