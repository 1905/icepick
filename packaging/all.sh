#!/usr/bin/env bash
# All four packages and the disk images for the Mac, one after the other, each with its own checks: packaging/all.sh
# Results: dist/release/ on a Linux build host, with SHA256SUMS and the signed latest.json. A log for each step is in target/log.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -z ${ICEPICK_EDITION:-} ]] || { echo "This makes a release of Icepick. Unset ICEPICK_EDITION for release packaging" >&2; exit 1; }
. packaging/version.sh
if grep -qE 'sha256:0{64}' crates/link/src/image.rs; then echo "No package yet: crates/link/src/image.rs waits for the digest of the GPU image" >&2; exit 1; fi
out=dist/release; rm -rf "$out"; mkdir -p "$out" target/log
make() {  # <file> <command>
  local file=$1 log=target/log/$1.log began=$SECONDS; shift
  if ! "$@" > "$log" 2>&1; then echo "FAILED: $file, see $log" >&2; tail -30 "$log" >&2; exit 1; fi
  case $file in *.zip) unzip -tq "dist/$file" > /dev/null ;; *.tar.gz) tar tzf "dist/$file" > /dev/null ;; esac
  cp "dist/$file" "$out/"
  grep '^ok: ' "$log"
  echo "$file, $(du -h "$out/$file" | cut -f1), $(( SECONDS - began )) s"
}
make "icepick-$version-linux-x86_64.tar.gz" packaging/linux/bundle.sh
make "Icepick-$version-mac-arm64.zip" packaging/macos/bundle.sh arm64
make "Icepick-$version-mac-x86_64.zip" packaging/macos/bundle.sh x86_64
make "Icepick-$version-mac-arm64.dmg" packaging/macos/dmg.sh arm64
make "Icepick-$version-mac-x86_64.dmg" packaging/macos/dmg.sh x86_64
make "icepick-$version-windows-x86_64.zip" packaging/windows/bundle.sh
make "icepick-cli-$version-linux-x86_64.tar.gz" packaging/cli/linux.sh
make "icepick-cli-$version-mac-arm64.tar.gz" packaging/cli/macos.sh arm64
make "icepick-cli-$version-mac-x86_64.tar.gz" packaging/cli/macos.sh x86_64
make "icepick-cli-$version-windows-x86_64.zip" packaging/cli/windows.sh
# Installers for the newest release (Desktop on macOS, standalone CLI on macOS/Linux).
cp packaging/macos/install-mac.sh "$out/"
cp packaging/cli/install-cli.sh "$out/"
# What tells every Icepick about this version. The packages without this file are a release that nobody hears of.
python3 packaging/latest.py "$out" "$version" "$tag"
cd "$out"
sha256sum -- *.zip *.dmg *.tar.gz latest.json install-mac.sh install-cli.sh > SHA256SUMS
cat SHA256SUMS
