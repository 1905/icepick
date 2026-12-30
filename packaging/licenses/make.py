"""Writes the licenses of everything that is linked into the programs: make.py <target> <file>.

Only what a user gets counts: no crates for tests, for building or for macros. The texts come from the sources that Cargo has
already, so it needs no network. A license that nobody has allowed here ends it with an error, and so does a crate without one.
"""

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROGRAMS = ("icepick-app", "icepick-cli")
# All of them allow to use and to pass on a closed program with their text beside it. MPL-2.0 also wants that everybody finds the
# source of its files: each entry has the address.
ALLOWED = {
    "0BSD", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0", "CDLA-Permissive-2.0",
    "ISC", "MIT", "MPL-2.0", "Unicode-3.0", "Unlicense", "Zlib",
}  # fmt: skip
TEXTS = re.compile(r"^(un)?licen[cs]e|^copying|^copyright|^notice", re.IGNORECASE)


# Not in a package: the rented GPU loads them. Their makers ask for these names and links.
MODELS = """The models that Icepick runs on the rented GPU:

Qwen4-35B-A3B Uncensored Heretic v3 by OS-Software
    Apache-2.0
    https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF

Muse-Glimmer-1.5-30B-Unbound by nokeep
    Apache-2.0
    https://nokeep.ai
    https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF"""


def allowed(expression):
    """The licenses of an SPDX expression that count for us, or None. For `A OR B` one of them is enough."""
    words = re.findall(r"\(|\)|[^\s()]+", expression.replace("/", " OR "))

    def one():
        word = words.pop(0)
        if word == "(":
            found = any_of()
            words.pop(0)
            return found
        if words[:1] == ["WITH"]:
            word = f"{word} WITH {words[1]}"
            del words[:2]
        return [word] if word in ALLOWED else None

    def all_of():
        parts = [one()]
        while words[:1] == ["AND"]:
            words.pop(0)
            parts.append(one())
        return None if None in parts else sum(parts, [])

    def any_of():
        parts = [all_of()]
        while words[:1] == ["OR"]:
            words.pop(0)
            parts.append(all_of())
        return next((p for p in parts if p), None)

    return any_of() if words else None


def crates(target, selected=PROGRAMS):
    """Name, version and license of each crate that is linked."""
    programs = [word for program in selected for word in ("-p", program)]
    kinds = "no-dev,no-build,no-proc-macro"
    command = ["cargo", "tree", "--locked", "--offline", "--target", target, *programs, "-e", kinds, "--prefix", "none", "-f", "{p}\t{l}"]
    lines = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.splitlines()
    found = set()
    for line in filter(None, lines):
        package, expression = line.replace(" (*)", "").split("\t")
        name, version, *place = package.split()
        # Ours have a path, and so has the copy of `gpui_platform_apple` that the Mac build changes a little.
        if place and "/crates/" in place[0]:
            continue
        found.add((name, version.removeprefix("v"), expression))
    return sorted(found)


def source(name, version):
    home = Path(subprocess.run(["sh", "-c", 'echo "${CARGO_HOME:-$HOME/.cargo}"'], capture_output=True, text=True).stdout.strip())
    return next(home.glob(f"registry/src/index.crates.io-*/{name}-{version}"), None)


def texts_of(folder, licenses):
    """The files of the crate. Some forget them: then the usual text, with the names of the authors."""
    files = sorted(f for f in folder.iterdir() if f.is_file() and TEXTS.match(f.name))
    if files:
        return [f.read_text(errors="replace").strip() for f in files]
    named = re.search(r"^authors = \[(.*?)\]", (folder / "Cargo.toml").read_text(), re.MULTILINE | re.DOTALL)
    authors = ", ".join(re.findall(r'"([^"]+)"', named[1])) if named else ""
    authors = authors or f"the authors of {folder.name}"
    usual = [HERE / f"{name}.txt" for name in licenses]
    missing = [f.name for f in usual if not f.exists()]
    if missing:
        sys.exit(f"{folder.name} has no license text, and packaging/licenses has no {', '.join(missing)}")
    return [f"Copyright (c) {authors}\n\n{f.read_text().strip()}" for f in usual]


def main():
    target, out = sys.argv[1], Path(sys.argv[2])
    selected = tuple(sys.argv[3:]) or PROGRAMS
    entries, bad, by_text = [], [], defaultdict(list)
    for name, version, expression in crates(target, selected):
        licenses, folder = allowed(expression), source(name, version)
        if not licenses:
            bad.append(f"{name} {version}: {expression or 'no license'}")
        elif not folder:
            bad.append(f"{name} {version}: its source is not here")
        else:
            entries.append(f"{name} {version}\n    {expression}\n    https://crates.io/crates/{name}/{version}")
            for text in texts_of(folder, licenses):
                by_text[text].append(f"{name} {version}")
    if bad:
        sys.exit("These parts cannot go into a package:\n  " + "\n  ".join(bad))
    rust = subprocess.run(["rustc", "--version"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()[1]
    entries.append(f"Rust standard library {rust}\n    MIT OR Apache-2.0\n    https://github.com/rust-lang/rust/blob/{rust}/COPYRIGHT names its own parts")
    mit = (HERE / "MIT.txt").read_text().strip()
    by_text[f"Copyright (c) The Rust Project Contributors\n\n{mit}"].append(f"Rust standard library {rust}")
    if "icepick-app" in selected:
        for font, file in (("Inter", "Inter-LICENSE.txt"), ("JetBrains Mono", "JetBrainsMono-LICENSE.txt")):
            entries.append(f"The font {font}\n    OFL-1.1")
            by_text[(ROOT / "crates/ui/assets/fonts" / file).read_text().strip()].append(f"The font {font}")

    line = "\n\n" + "-" * 100 + "\n"
    texts = [f"{line}For {', '.join(users)}\n\n{text}" for text, users in by_text.items()]
    head = "Icepick has parts that other people made. Thank you! These are the parts, and below them the texts of their licenses."
    out.write_text(head + "\n\n" + "\n\n".join(entries) + "\n\n" + MODELS + "".join(texts) + "\n")
    print(f"ok: licenses of {len(entries)} parts, {len(by_text)} texts, {out.stat().st_size // 1024} KB")


main()
