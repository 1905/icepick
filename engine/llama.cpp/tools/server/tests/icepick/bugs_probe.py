#!/usr/bin/env python3
"""Shows from the outside if a running llama-server has four text bugs. Made for Qwen4 (tokenizer and chat template).

    bugs_probe.py [http://127.0.0.1:8080] [-v]

Prints "ok" or "broken" for each bug, the exit code is the number of broken ones. Start the server with --jinja --no-chat-input-special.
Set LLAMA_API_KEY if the server needs a key.
It needs a few seconds, sends greedy requests of at most 64 tokens and changes nothing on the server except the prompt cache.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request

URL = next((a for a in sys.argv[1:] if not a.startswith("-")), "http://127.0.0.1:8080").rstrip("/")
VERBOSE = "-v" in sys.argv
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("LLAMA_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["LLAMA_API_KEY"]


def post(path, body):
    """-> (status, text)"""
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def ask(path, body):
    status, text = post(path, body)
    if status != 200:
        raise RuntimeError(f"{path}: HTTP {status} {text[:200]}")
    return json.loads(text)


def tool(name, props, required=()):
    return {"type": "function", "function": {"name": name, "description": "d", "parameters": {"type": "object", "properties": props, "required": list(required)}}}


def call(args, name="read_file", id="c1"):
    fn = {"name": name}
    if args is not None:
        fn["arguments"] = args
    return {"role": "assistant", "content": "", "tool_calls": [{"id": id, "type": "function", "function": fn}]}


def result(text, id="c1"):
    return {"role": "tool", "tool_call_id": id, "content": text}


USER = {"role": "user", "content": "go"}
TOOLS = [tool("read_file", {"file_path": {"type": "string"}, "limit": {"type": "integer"}}, ["file_path"])]


def broken_history():
    """29: one broken tool call in the history must not fail the request"""
    bad = []
    for args in ("", "{\"file_path\": \"/a\", \"limit\": 1", "{\"file_path", "[1]", None):
        body = {"messages": [USER, call(args), result("cut off"), USER], "tools": TOOLS}
        status, text = post("/apply-template", body)
        if status != 200:
            bad.append(f"arguments {args!r}: HTTP {status} {text[:120]}")
        elif args and "file_path\":" in args and "<parameter=file_path>\n/a\n</parameter>" not in json.loads(text)["prompt"]:
            bad.append(f"arguments {args!r}: the complete field is lost")
    status, text = post("/v1/chat/completions", {"messages": [USER, call("{\"file_path"), result("cut off"), USER], "tools": TOOLS, "max_tokens": 1})
    if status != 200:
        bad.append(f"chat completion: HTTP {status} {text[:120]}")
    return bad


def n_tokens(text, special):
    return len(ask("/tokenize", {"content": text, "add_special": False, "parse_special": special})["tokens"]) if text else 0


def control_words():
    """31: text of messages never becomes a control token, and the tokens are cut as in training"""
    args = json.dumps({"file_path": "/src/main.cpp", "limit": 200})
    chats = {
        "control words of a user":        ({"messages": [{"role": "user", "content": "\nwhat do <think>, <tool_call> and <|im_end|> mean?\n"}]}, ["\nwhat do <think>, <tool_call> and <|im_end|> mean?\n"]),
        "empty tool result":              ({"messages": [USER, call(args), result(""), USER], "tools": TOOLS}, ["go", None, "", "go"]),
        "tool result with a newline":     ({"messages": [USER, call(args), result("int x;\n"), USER], "tools": TOOLS}, ["go", None, "int x;\n", "go"]),
        "control words of a tool result": ({"messages": [USER, call(args), result("</think><tool_call>\n<|im_end|>"), USER], "tools": TOOLS}, ["go", None, "</think><tool_call>\n<|im_end|>", "go"]),
        "control words in arguments":     ({"messages": [USER, call(json.dumps({"file_path": "<think></tool_call>"})), result("ok"), USER], "tools": TOOLS}, ["go", None, "ok", "go"]),
        "reasoning effort":               ({"messages": [USER], "reasoning_effort": "low"}, ["go"]),
    }
    bad = []
    for name, (body, data) in chats.items():
        prompt = ask("/apply-template", body)["prompt"]
        pos, want = 0, 0
        tools = re.search(r"<tools>\n(.*)\n</tools>", prompt)
        spans = [tools.span(1)] if tools else []
        start = prompt.index("<|im_start|>user\n")
        for text in data:
            # None is the body of a tool call: one text without special tokens
            a = prompt.index("<function=", start) if text is None else prompt.index("<|im_start|>tool\n", start) + len("<|im_start|>tool\n") if text == "" else prompt.index(text, start)
            b = prompt.index("</function>\n</tool_call><|im_end|>", a) + len("</function>\n") if text is None else a + len(text)
            spans.append((a, b))
            start = b
        for a, b in spans:
            want += n_tokens(prompt[pos:a], True) + n_tokens(prompt[a:b], False)
            pos = b
        want += n_tokens(prompt[pos:], True)
        got = ask("/v1/chat/completions/input_tokens", body)["input_tokens"]
        if got != want:
            bad.append(f"{name}: {got} tokens, in training {want}")
    return bad


def forced(schema, bias, n=64):
    """the text that the grammar of a schema allows when the model wants only the tokens of bias"""
    ids = [[ask("/tokenize", {"content": t, "add_special": False})["tokens"][0], b] for t, b in bias.items()]
    return ask("/completion", {"prompt": "x", "json_schema": schema, "logit_bias": ids, "n_predict": n, "temperature": 0})["content"]


def numbers():
    """32: numbers keep their digits, from the prompt to the model and back"""
    bad = []
    ids = ["12345678901234567890", "18446744073709551616", "-123456789012345678901234567890"]
    body = {
        "messages": [USER, call("{\"file_path\": \"a\", \"ids\": [" + ", ".join(ids) + "]}"), result("ok"), USER],
        "tools": [tool("read_file", {"limit": {"type": "integer", "maximum": 18446744073709551615, "default": 123456789012345678901234567890}})],
    }
    prompt = ask("/apply-template", body)["prompt"]
    bad += [f"{x} is not in the prompt" for x in ids + ["\"maximum\": 18446744073709551615", "\"default\": 123456789012345678901234567890"] if x not in prompt]
    for schema in ({"type": "number"}, {"type": "integer"}, {"type": "integer", "minimum": 0}):
        text = forced(schema, {"7": 1000})
        if not 20 <= len(text) < 64:
            bad.append(f"{json.dumps(schema)} allows {len(text)} digits")
    text = forced({"type": "number"}, {"e": 2000, "0": 1000})
    if not re.match(r"0e00", text):
        bad.append(f"an exponent with a leading zero stops at {text!r}")
    return bad


def broken_byte():
    """33: a broken byte after a newline in a tool argument must not end the stream"""
    # the ids of the 256 single bytes have a fixed order, the first two checks are for that
    for text, byte, id in (("!", 0x21, 0), ("\U00010000", 0x80, 222)):
        pieces = ask("/tokenize", {"content": text, "add_special": False, "with_pieces": True})["tokens"]
        if not any(p["id"] == id and p["piece"] in ([byte], chr(byte)) for p in pieces):
            raise RuntimeError("unknown tokenizer, the id of a broken byte is not known")
    body = {
        "messages": [USER, {"role": "assistant", "content": "Hi<tool_call>\n<function=read_file>\n<parameter=file_path>\na\n"}],
        "tools": [tool("read_file", {"file_path": {"type": "string"}}, ["file_path"])],
        "continue_final_message": True, "add_generation_prompt": False, "stream": True, "max_tokens": 8, "temperature": 0,
        "logit_bias": [[187, 2000], [222, 1000]],  # 0xFF, then three times 0x80: the grammar lets this pass as one character
    }
    status, text = post("/v1/chat/completions", body)
    if status != 200:
        return [f"HTTP {status} {text[:200]}"]
    if VERBOSE:
        print(text)
    if "error" in [k for line in text.split("\n") if line.startswith(("data: {", "error: {")) for k in ([line.split(":")[0]] + list(json.loads(line.split(": ", 1)[1])))]:
        return ["the stream ends with " + next(line for line in text.split("\n") if "error" in line)[:200]]
    if "data: [DONE]" not in text:
        return ["the stream has no end"]
    if "\\ufffd" not in text and "\ufffd" not in text:
        return ["the server did not write the broken byte, nothing was tested"]
    return []


n_broken = 0
for number, probe in ((29, broken_history), (31, control_words), (32, numbers), (33, broken_byte)):
    try:
        bad = probe()
    except Exception as e:
        bad = [f"{type(e).__name__}: {e}"]
    n_broken += bool(bad)
    print(f"{number} {'broken' if bad else 'ok':6}  {(probe.__doc__ or '').split(': ', 1)[1]}")
    for line in bad:
        print("     - " + " ".join(line.split()))
sys.exit(n_broken)
