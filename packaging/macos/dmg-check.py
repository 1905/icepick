"""Takes a .dmg apart again on Linux: dmg-check.py <file.dmg> <folder that went in> <disk before it was packed> <program hfsplus> <ICEPICK or DEV>.

Unpacks it without the tool that packed it, checks the sums that a Mac checks before it opens the file, and compares each name, right
and byte with the folder. Only a Mac can say how the window looks.
"""

import os
import plistlib
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

SECTOR = 512
packed, folder, disk, hfsplus, edition = sys.argv[1:]


def must(true, what):
    if not true:
        sys.exit(f"FAILED: {packed}: {what}")


data = open(packed, "rb").read()
end = data[-SECTOR:]
must(end[:4] == b"koly", "no end of a disk image")
start, length = struct.unpack(">QQ", end[24:40])
where, size = struct.unpack(">QQ", end[216:232])
signature, signature_size = struct.unpack(">QQ", end[296:312])
kind, _, data_sum = struct.unpack(">III", end[80:92])
main_kind, _, main_sum = struct.unpack(">III", end[352:364])
sectors = struct.unpack(">Q", end[492:500])[0]
must(kind == main_kind == 2, "sums of another kind")
must(zlib.crc32(data[start : start + length]) == data_sum, "the sum of the packed data is wrong")
must(edition == "DEV" or signature and data[signature : signature + 4] == b"\xfa\xde\x0c\xc0" and signature + signature_size == len(data) - SECTOR, "no signature")

out, sums, found = bytearray(sectors * SECTOR), b"", None
for part in plistlib.loads(data[where : where + size])["resource-fork"]["blkx"]:
    table = part["Data"]
    must(table[:4] == b"mish", "a part without a table")
    first, count = struct.unpack(">QQ", table[8:24])
    part_sum = struct.unpack(">I", table[72:76])[0]
    for i in range(struct.unpack(">I", table[200:204])[0]):
        kind, _, sector, number, at, size = struct.unpack(">IIQQQQ", table[204 + 40 * i : 244 + 40 * i])
        if kind in (0x7FFFFFFE, 0xFFFFFFFF):
            continue
        piece = data[start + at : start + at + size]
        piece = {0: lambda: bytes(number * SECTOR), 2: lambda: bytes(number * SECTOR), 1: lambda: piece, 0x80000005: lambda: zlib.decompress(piece)}[kind]()
        must(len(piece) == number * SECTOR, "a piece has another length")
        out[(first + sector) * SECTOR : (first + sector + number) * SECTOR] = piece
    if part_sum:
        must(zlib.crc32(out[first * SECTOR : (first + count) * SECTOR]) == part_sum, f"the sum of {part['Name']} is wrong")
    sums += struct.pack(">I", part_sum)
    if "Apple_HFS" in part["Name"]:
        must(found is None, "two disks in one image")
        found = first * SECTOR
must(zlib.crc32(sums) == main_sum, "the sum of all parts is wrong")
before = Path(disk).read_bytes()
must(found is not None and out[found : found + len(before)] == before, "the disk in it is not the one that was packed")


def tree(top):
    """Each name with its rights, and where it leads to or what is in it."""
    for at, folders, files in os.walk(top):
        for name in folders + files:
            path = Path(at, name)
            what = os.readlink(path) if path.is_symlink() else None if path.is_dir() else path.read_bytes()
            yield str(path.relative_to(top)), (path.is_symlink() or path.stat().st_mode & 0o7777, what)


outside = dict(tree(folder)) | {"Applications": (True, "/Applications")}
with tempfile.TemporaryDirectory(dir=Path(disk).parent) as again:
    subprocess.run([hfsplus, disk, "extractall", "/", again], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    inside = dict(tree(again))
must(inside.keys() == outside.keys(), f"other names: {sorted(inside.keys() ^ outside.keys())}")
for name in outside:
    must(inside[name] == outside[name], f"{name} is not the same, or has other rights: {inside[name][0]}")
app = next(name for name in outside if name.endswith(".app"))
for name in (app, "Applications", "background.png"):
    must(name.encode("utf-16-be") in outside[".DS_Store"][1], f"the window has no place for {name}: packaging/macos/disk/layout.py")
print(f"ok: {len(outside)} names in the disk image are the same as before, all sums right" + (", signed" if signature else ""))
