#!/usr/bin/env bash
# Makes dist/<icepick-cli|icepick-dev-cli>-<version>-linux-x86_64.tar.gz on Linux.
# Static musl binary with zero glibc, X11, or Wayland dependencies. Works for normal & ICEPICK_EDITION=dev.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
. packaging/version.sh
. packaging/edition.sh
packaging/linux/cli.sh

bin=dist/$edition_id-linux-x86_64
name=$cli_pkg-$version-linux-x86_64
to=$PWD/dist/$name
rm -rf "$to" "$to.tar.gz"
mkdir -p "$to"
install -m 755 "$bin" "$to/icepick"
python3 packaging/licenses/make.py x86_64-unknown-linux-musl "$to/LICENSES.txt" icepick-cli

# Verify static x86-64 ELF with zero dynamic library dependencies (no glibc, X11, or Wayland).
kind=$(file -b "$to/icepick")
[[ $kind == ELF\ 64-bit\ LSB*x86-64*static* ]] || { echo "FAILED: icepick is not a static x86-64 ELF: $kind" >&2; exit 1; }
needed=$(readelf -d "$to/icepick" 2>/dev/null | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p' || true)
[[ -z $needed ]] || { echo "FAILED: static CLI has dynamic dependencies: $needed" >&2; exit 1; }
says "$to/icepick"
packaging/check.sh "$to/icepick" 'Icepick is running. Press Ctrl+C to stop this process'

gzip_level=-9
if [[ $edition == DEV ]]; then gzip_level=-1; fi
GZIP=$gzip_level tar czf "$to.tar.gz" -C "$PWD/dist" --owner=0 --group=0 "$name"
echo "ok: $name.tar.gz, $(du -h "$to.tar.gz" | cut -f1), static Linux x86_64 standalone CLI"
