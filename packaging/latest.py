"""Writes `latest.json`, the signed list that tells each Icepick about a new version: latest.py <folder with the packages> <version> <tag>.
With ICEPICK_EDITION=dev it is the list of Icepick Dev, with another first line and another key. What is new comes from ICEPICK_NOTES then.

The text of the list is a string in the file, so that what is signed and what the program reads are the same bytes. The key signs only a
release: a package that is not from a Git tag gets a list without a signature, and so does a machine without the key. No Icepick takes those.
Uses openssl of the system. The time is the one of ICEPICK_BUILD.
"""

import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# What tells the two Icepicks apart is in one place: the first line of the signed text and the public key.
SOURCE = ROOT / "crates/model/src/edition.rs"
EDITION = {"": "ICEPICK", "dev": "DEV"}[os.environ.get("ICEPICK_EDITION", "")]
VALUES = SOURCE.read_text().split(f"pub const {EDITION}: ")[1].split("\n};")[0]
WHAT = re.search(r'^    list: "(.*)\\n",$', VALUES, re.MULTILINE)[1].encode() + b"\n"
PUBLIC = SOURCE.parent / re.search(r'^    list_key: include_str!\("(.*)"\),$', VALUES, re.MULTILINE)[1]
KEY = Path.home() / ".config/icepick-update-key" / {"ICEPICK": "key.pem", "DEV": "dev.pem"}[EDITION]
# Somebody else may have the key: this command gets the text on its input and gives back the 64 bytes of the signature.
SIGN = os.environ.get("ICEPICK_UPDATE_SIGN", "")
SYSTEMS = {
    "ICEPICK": {
        "linux-x86_64": "icepick-{}-linux-x86_64.tar.gz",
        "mac-arm64": "Icepick-{}-mac-arm64.zip",
        "mac-x86_64": "Icepick-{}-mac-x86_64.zip",
        "windows-x86_64": "icepick-{}-windows-x86_64.zip",
    },
    "DEV": {
        "linux-x86_64": "icepick-dev-{}-linux-x86_64.tar.gz",
        "mac-arm64": "Icepick-Dev-{}-mac-arm64.zip",
        "mac-x86_64": "Icepick-Dev-{}-mac-x86_64.zip",
        "windows-x86_64": "icepick-dev-{}-windows-x86_64.zip",
    },
}[EDITION]


def notes(version):
    """What CHANGELOG.md says about this version, as plain lines: one for each point."""
    if EDITION == "DEV":
        return os.environ.get("ICEPICK_NOTES", "").strip()
    text = (ROOT / "CHANGELOG.md").read_text()
    found = re.search(rf"^## {re.escape(version)} .*?\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if not found:
        return ""
    body = re.sub(r"^###+\s+.*$", "", found[1], flags=re.MULTILINE).strip()
    lines = [ln for ln in re.split(r"\n\s*\n|\n(?=- )", body) if ln.strip()]
    plain = [re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(line.split())) for line in lines]
    return "\n".join(re.sub(r"\*\*|`", "", line).removeprefix("- ") for line in plain)


def openssl(*words):
    done = subprocess.run(["openssl", *words], capture_output=True)
    return done.stdout if done.returncode == 0 else None


def signature(message, key):
    """Fails if the key is not the other half of the one in the program: nobody would take the list."""
    with tempfile.TemporaryDirectory() as folder:
        text, signed, public = (Path(folder) / name for name in ("text", "signed", "public"))
        text.write_bytes(message)
        if SIGN:
            done = subprocess.run(shlex.split(SIGN), input=message, capture_output=True)
            if done.returncode or len(done.stdout) != 64:
                sys.exit(f"FAILED: {SIGN} does not sign: {done.stderr.decode(errors='replace').strip()}")
            signed.write_bytes(done.stdout)
        elif openssl("pkeyutl", "-sign", "-inkey", str(key), "-rawin", "-in", str(text), "-out", str(signed)) is None:
            sys.exit(f"FAILED: {key} does not sign")
        own = base64.b64decode(os.environ.get("ICEPICK_UPDATE_TEST_KEY") or PUBLIC.read_text())
        public.write_bytes(bytes.fromhex("302a300506032b6570032100") + own)
        look = ("-pubin", "-keyform", "DER", "-inkey", str(public), "-rawin", "-in", str(text), "-sigfile", str(signed))
        if openssl("pkeyutl", "-verify", *look) is None:
            sys.exit("FAILED: the key is not the one that the program knows")
        return base64.b64encode(signed.read_bytes()).decode()


def main():
    folder, version, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    packages = {}
    for system, name in SYSTEMS.items():
        file = folder / name.format(version)
        if file.exists():
            content = file.read_bytes()
            packages[system] = {"name": file.name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    built = int(os.environ["ICEPICK_BUILD"].split()[-1])
    text = json.dumps({"version": version, "tag": tag, "built": built, "notes": notes(version), "packages": packages}, ensure_ascii=False)
    key = Path(os.environ.get("ICEPICK_UPDATE_KEY", KEY))
    why = "it is not from a Git tag" if not tag else "there is no key here" if not (SIGN or key.exists()) else ""
    signed = "" if why else signature(WHAT + text.encode(), key)
    (folder / "latest.json").write_text(json.dumps({"list": text, "signature": signed}) + "\n")
    print(f"latest.json, NOT SIGNED, because {why}. No Icepick takes it" if why else f"ok: latest.json, signed, for {', '.join(packages)}")


main()
