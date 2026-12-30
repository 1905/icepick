#!/usr/bin/env python3
"""Make common/draft-vocab-qwen4.inc: the token ids that the guesser scores with --spec-draft-vocab, the most useful first.

    make.py vocab.json[.gz] recordings... > ../../common/draft-vocab-qwen4.inc      (the report goes to stderr)

vocab.json: the tokenizer.ggml.* fields of the GGUF without the prefix (tokens, merges, token_type). Needs numpy and tokenizers 0.21.
recordings: folders with a steps.jsonl of tools/xray, only to report how many kept guesses the list covers.

Counted text, none of it is stored here:
- the Go module cache, the Cargo registry and the uv cache of the machine: only packages of public hosts that carry an
  MIT, BSD, ISC or Apache-2.0 licence file. That gives Go, Rust, Python, C, SQL, JSON, YAML, shell and English documentation
- git checkouts given with DRAFT_VOCAB_REPOS (MIT): llama.cpp and t3code were used, for C++ and TypeScript
- Russian: README files in Russian of the same packages, and the Russian messages of Django (BSD) if it is there
One of ten packages is held out and only used for the report.
"""
import collections, glob, gzip, hashlib, json, os, re, sys
import numpy as np
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

N_LIST   = 81920
CAP      = 24 << 20  # bytes of each kind that are counted
CAP_HELD = 3 << 20
HOME     = os.path.expanduser("~")
HOSTS    = ("github.com", "golang.org", "google.golang.org", "gopkg.in", "k8s.io", "sigs.k8s.io", "go.uber.org", "go.opentelemetry.io")
PRIVATE  = re.compile(r"1905|emcd|redaudit|1x-|kass", re.I)
LICENCE  = re.compile(r"permission is hereby granted, free of charge|redistribution and use in source and binary forms|apache license|permission to use, copy, modify, and/or distribute", re.I)
WEIGHT   = {"go": 2, "py": 2, "rs": 1.5, "ts": 1.5, "cpp": .7, "sql": .7, "json": 1, "yaml": .5, "sh": .7, "en": 3, "ru": 1.5, "tool": 2}
KINDS    = {".go": "go", ".py": "py", ".rs": "rs", ".ts": "ts", ".tsx": "ts", ".js": "ts", ".c": "cpp", ".h": "cpp", ".cpp": "cpp", ".sql": "sql", ".json": "json",
            ".yaml": "yaml", ".yml": "yaml", ".toml": "yaml", ".sh": "sh", ".md": "en", ".rst": "en"}

def packages():
    for host in HOSTS:
        base = f"{HOME}/go/pkg/mod/{host}"
        for d, dirs, _ in os.walk(base):
            if "@" in os.path.basename(d):
                yield d; dirs[:] = []
            elif d.count("/") - base.count("/") > 4: dirs[:] = []
    yield from glob.glob(f"{HOME}/.cargo/registry/src/*/*")
    yield from glob.glob(f"{HOME}/.cache/uv/archive-v0/*")
    yield from filter(None, os.environ.get("DRAFT_VOCAB_REPOS", "").split(":"))

def permissive(d):
    for f in glob.glob(f"{d}/LICEN[SC]E*") + glob.glob(f"{d}/COPYING*") + glob.glob(f"{d}/*.dist-info/LICEN[SC]E*") + glob.glob(f"{d}/*.dist-info/licenses/LICEN[SC]E*"):
        try:
            t = " ".join(open(f, encoding="utf8", errors="ignore").read(20000).split())
        except OSError: continue
        if "GNU " not in t[:3000] and LICENCE.search(t): return True
    return False

def collect():
    text = {k: ([], []) for k in WEIGHT}; size = collections.Counter(); names = set(); seen = set()
    for d in sorted(packages(), key=lambda d: hashlib.sha1(d.encode()).digest()):
        name = re.sub(r"@.*|-\d[\w.+-]*$", "", d.replace(HOME, ""))
        if PRIVATE.search(name) or name in seen or not permissive(d): continue
        seen.add(name); held = int(hashlib.sha1(name.encode()).hexdigest(), 16) % 10 == 0
        quota = collections.Counter()
        for p, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if x not in ("node_modules", ".git", "testdata", "vendor", "dist", "build")]
            for f in files:
                kind = KINDS.get(os.path.splitext(f)[1])
                if re.search(r"(_|\.|-)ru\.(md|po)$", f, re.I) or ("/ru/" in p + "/" and f.endswith((".md", ".po"))): kind = "ru"
                if not kind or size[kind, held] >= (CAP_HELD if held else CAP) or quota[kind] > 2 << 20: continue
                try:
                    b = open(f"{p}/{f}", "rb").read(200000)
                    t = b.decode("utf8")
                except (OSError, UnicodeDecodeError): continue
                if "Code generated" in t[:400] or len(t) < 40 or t.count("\n") < len(t)/400: continue
                if kind == "en" and sum(ord(c) > 0x24F for c in t[:4000]) > 200: continue
                text[kind][held].append(t); size[kind, held] += len(b); quota[kind] += len(b); names.add(name)
                # what a tool call holds: a file as a JSON string
                if kind in ("go", "py", "rs", "ts", "sql") and size["tool", held] < (CAP_HELD if held else CAP) and hash(t[:50]) % 4 == 0:
                    s = json.dumps({"path": f"{os.path.basename(p)}/{f}", "content": t[:8000]}, ensure_ascii=False)
                    text["tool"][held].append(s); size["tool", held] += len(s)
    print(f"{len(names)} packages", {k: f"{size[k, 0]/1e6:.1f}+{size[k, 1]/1e6:.1f} MB" for k in WEIGHT}, file=sys.stderr)
    return text

def main():
    f = sys.argv[1]
    v = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
    tokens, types = v["tokens"], np.array(v["token_type"]); n = len(tokens)
    tk = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(tokens)}, merges=[tuple(m.split(" ")) for m in v["merges"]]))
    pat = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])

    def count(texts):
        c = np.zeros(n, np.int64)
        for i in range(0, len(texts), 512):
            for e in tk.encode_batch_fast(texts[i:i + 512], add_special_tokens=False): c += np.bincount(e.ids, minlength=n)
        return c

    cache = os.environ.get("DRAFT_VOCAB_COUNTS") # keep the counts of a run, to try other weights
    if cache and os.path.exists(cache):
        z = np.load(cache); train, held = ({k: z[f"{p}_{k}"] for k in WEIGHT} for p in ("train", "held"))
    else:
        text = collect()
        train = {k: count(a) for k, (a, _) in text.items()}; held = {k: count(b) for k, (_, b) in text.items()}
        if cache: np.savez(cache, **{f"train_{k}": c for k, c in train.items()}, **{f"held_{k}": c for k, c in held.items()})

    # raw bytes of the byte-level letters
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; cs = bs[:]; m = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + m); m += 1
    back = {chr(c): b for b, c in zip(bs, cs)}
    raw = [bytes(back.get(ch, 63) for ch in t) if types[i] == 1 else t.encode() for i, t in enumerate(tokens)]

    score = sum(w*train[k]/max(1, train[k].sum()) for k, w in WEIGHT.items())
    # the counted text has few everyday words, and the kept guesses of prose show it. The order of the ids is the order in which
    # the tokenizer learned the pairs, so a low id is a common piece: a token gets the better one of its two ranks
    ascii_ = np.array([types[i] == 1 and all(b < 128 for b in r) for i, r in enumerate(raw)])
    cyr    = np.array([bool(re.fullmatch(r"[ \u0400-\u045f]+", r.decode("utf8", "replace"))) for r in raw])
    rank   = lambda s: np.argsort(np.argsort(-s, kind="stable"), kind="stable")
    by_id  = np.where(ascii_, np.cumsum(ascii_) - 1, np.where(cyr, 6*np.cumsum(cyr), 10**9))
    score  = -np.minimum(rank(score), by_id).astype(float)
    always = (types == 3) & np.array([t in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>") for t in tokens])
    always |= np.array([types[i] == 1 and (len(r) == 1 or not r.strip()) for i, r in enumerate(raw)]) & (np.arange(n) < 248044)
    always |= np.array([types[i] == 1 and len(r) <= 3 and all(33 <= b < 127 and not chr(b).isalpha() for b in r) for i, r in enumerate(raw)])
    score[always] += 10**10; score[types == 5] = -10**10
    order = np.argsort(-score, kind="stable")[:N_LIST]
    print(f"always {int(always.sum())}, seen in the text {int((sum(train.values()) > 0).sum())}, Cyrillic in the vocabulary {int(cyr.sum())}, in the list {int(cyr[order].sum())}", file=sys.stderr)

    sizes = (16384, 32768, 49152, 65536, 81920)
    print("share of the words of held-out text that the list covers, in percent\n" + f"{'':10}" + "".join(f"{s:>9}" for s in sizes), file=sys.stderr)
    for k, c in held.items():
        if c.sum(): print(f"{k:10}" + "".join(f"{100*c[order[:s]].sum()/c.sum():9.3f}" for s in sizes) + f"   of {c.sum()} words", file=sys.stderr)
    piece = {r: i for i, r in enumerate(raw)}
    for d in sys.argv[2:]:
        kept, wrong = [], []
        for line in open(f"{d}/steps.jsonl"):
            for g in json.loads(line).get("guesses") or []:
                if g.get("source") == "mtp" and g["text"].encode() in piece: (kept if g["kept"] else wrong).append(piece[g["text"].encode()])
        if kept: print(f"{os.path.basename(d.rstrip('/')):16} kept guesses inside:" + "".join(f"{100*np.isin(kept, order[:s]).mean():9.2f}" for s in sizes) + f"   of {len(kept)} kept, {len(wrong)} refused", file=sys.stderr)

    h = 0xcbf29ce484222325 # FNV-1a of all token texts, common/speculative.cpp compares it with the loaded vocabulary
    for b in b"".join(t.encode() + b"\0" for t in tokens): h = (h ^ b)*0x100000001b3 & 0xffffffffffffffff
    print(f"// made by tools/draft-vocab/make.py, the most useful token first\nstatic const uint64_t draft_vocab_qwen4_hash = 0x{h:016x}ull; // of a vocabulary with {n} tokens\nstatic const llama_token draft_vocab_qwen4[] = {{")
    for i in range(0, N_LIST, 24): print(",".join(map(str, order[i:i + 24])) + ",")
    print("};")

main()
