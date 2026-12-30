#!/usr/bin/env bash
# Builds static musl `icepick` for servers on a Linux build host: one static file without any library of the system.
# Result: dist/icepick-linux-x86_64 (or dist/icepick-dev-linux-x86_64 with ICEPICK_EDITION=dev).
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
. packaging/version.sh
. packaging/edition.sh
target=x86_64-unknown-linux-musl
if [[ ! -d $RUSTUP_HOME/toolchains/$rust_version-x86_64-unknown-linux-gnu/lib/rustlib/$target ]]; then
  rustup target add "$target" >/dev/null 2>&1
fi
profile=release to_target=$PWD/target-musl
[[ $edition == DEV ]] && profile=quick to_target=$PWD/target-musl-dev
reg=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/index.crates.io-*/ | head -1)
# `ring` has C code. zig compiles it for musl, as for the Mac.
export PATH=${ICEPICK_MACOS_XBUILD:-$tools}/zig:$PATH CARGO_TARGET_DIR=$to_target
export RUSTFLAGS="--remap-path-prefix=$reg= --remap-path-prefix=$PWD=icepick --remap-path-prefix=$(rustc --print sysroot)=rust"
if [[ $edition != DEV ]]; then
  RUSTFLAGS+=" -Clink-arg=-Wl,--gc-sections"
fi
cargo zigbuild --profile "$profile" --locked --target "$target" -p icepick-cli
mkdir -p dist; out=dist/$edition_id-linux-x86_64
cp "$CARGO_TARGET_DIR/$target/$profile/icepick" "$out"
file "$out" | grep -q 'static' || { echo "FAILED: not static: $(file "$out")" >&2; exit 1; }
says "$out"
packaging/check.sh "$out" 'Icepick is running. Press Ctrl+C to stop this process'
echo "ok: $out ($("$out" --version)), $(du -h "$out" | cut -f1)"
