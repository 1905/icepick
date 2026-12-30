#!/usr/bin/env bash
# Makes dist/<icepick-cli|icepick-dev-cli>-<version>-mac-<arm64|x86_64>.tar.gz on Linux, for macOS 14 and newer.
# Standalone CLI only (no GUI app). With ICEPICK_EDITION=dev it builds icepick-dev-cli.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
. packaging/version.sh
. packaging/edition.sh
arch=$1; folder=aarch64; [[ $arch == arm64 ]] || folder=$arch
if [[ $edition == DEV ]]; then
  built=target-mac-dev/$folder-apple-darwin/quick
else
  built=target-mac/$folder-apple-darwin/release
fi
packaging/macos/build.sh "$arch" icepick-cli

name=$cli_pkg-$version-mac-$arch
to=$PWD/dist/$name
rm -rf "$to" "$to.tar.gz"
mkdir -p "$to"
install -m 755 "$built/icepick" "$to/icepick"
python3 packaging/licenses/make.py "$folder-apple-darwin" "$to/LICENSES.txt" icepick-cli

# Ad-hoc sign with hardened runtime (`rcodesign` on PATH or RCODESIGN).
rcodesign=${RCODESIGN:-$(command -v rcodesign || echo "${ICEPICK_TOOLS:-$HOME/.cache/icepick-tools}/bin/rcodesign")}
said=$("$rcodesign" sign --code-signature-flags runtime "$to/icepick" 2>&1) || { echo "$said" >&2; exit 1; }
"$rcodesign" print-signature-info "$to/icepick" | grep -E 'flags: .*ADHOC.*RUNTIME' | sort -u ||
  { echo "FAILED: icepick has no signature with hardened runtime" >&2; exit 1; }

otool=${LLVM_OTOOL:-$(command -v llvm-otool || echo /usr/lib/llvm-14/bin/llvm-otool)}
[[ $(file -b "$to/icepick") == *"Mach-O 64-bit $arch executable"* ]] || { echo "FAILED: icepick is not for $arch" >&2; exit 1; }
# Into a variable: `grep -q` closes the pipe early, and that counts as an error here.
commands=$("$otool" -l "$to/icepick"); [[ $commands == *"minos 14.0"* ]] || { echo "FAILED: icepick needs another system" >&2; exit 1; }
foreign=$("$otool" -L "$to/icepick" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/)' || true)
[[ -z $foreign ]] || { echo "FAILED: libraries that a Mac does not have: $foreign" >&2; exit 1; }
packaging/check.sh "$to/icepick" 'Icepick is running. Press Ctrl+C to stop this process'

gzip_level=-9
if [[ $edition == DEV ]]; then gzip_level=-1; fi
GZIP=$gzip_level tar czf "$to.tar.gz" -C "$PWD/dist" --owner=0 --group=0 "$name"
echo "ok: $name.tar.gz, $(du -h "$to.tar.gz" | cut -f1), macOS $arch standalone CLI"
