#!/usr/bin/env bash
# Builds the Mac program on Linux: packaging/macos/build.sh <arm64|x86_64> <package> [cargo options].
# Result: target-mac/<aarch64|x86_64>-apple-darwin/release/, and with ICEPICK_EDITION=dev target-mac-dev/…/quick/.
# With DO=clippy it only checks the code, which takes a moment instead of minutes.
# Two things differ from a normal build:
#  - gpui_platform_apple 0.3.0 makes its shader file only on a Mac. The copy below makes it on Linux too, and always works like its
#    feature `runtime_shaders`: the Mac compiles the shaders when the program starts. The other way needs Apple's `xcrun`.
#  - The linker of zig does not know `section$start$…`, which `ctor` needs. Rust's own lld does.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
arch=$1 package=$2; shift 2
case $arch in arm64) target=aarch64-apple-darwin ;; x86_64) target=$arch-apple-darwin ;; *) echo "no Mac with $arch" >&2; exit 1 ;; esac
reg=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/index.crates.io-*/ | head -1)
cargo fetch --locked --target "$target"
profile=release to=$PWD/target-mac
# A folder and a profile of its own, which keep what has not changed: Cargo.toml says why it is quick.
[[ ${ICEPICK_EDITION:-} == dev ]] && profile=quick to=$PWD/target-mac-dev
out=$to/patched; rm -rf "$out.new"; mkdir -p "$out.new"
cp -r "$reg/gpui_platform_apple-0.3.0" "$out.new/gpui_platform_apple"; ln -s "$reg/gpui-0.3.0" "$out.new/gpui"
p=$out.new/gpui_platform_apple
only='any(target_os = "macos", target_os = "ios")'
sed -i "s/^\[target\.'cfg($only)'\.build-dependencies\./[build-dependencies./" "$p/Cargo.toml"
sed -i "/^ *#\[cfg($only)\]\$/d; s/^    apple_build::run();/    if std::env::var(\"CARGO_CFG_TARGET_OS\").as_deref() == Ok(\"macos\") { apple_build::run(); }/" "$p/build.rs"
sed -i 's/cfg(not(feature = "runtime_shaders"))/cfg(any())/; s/cfg(feature = "runtime_shaders")/cfg(all())/' "$p/build.rs" "$p/src/metal_renderer.rs"
grep -q 'Ok("macos")' "$p/build.rs" && grep -q '^\[build-dependencies.cbindgen\]' "$p/Cargo.toml" && ! grep -rq runtime_shaders "$p/build.rs" "$p/src" || { echo "gpui_platform_apple changed, look at this script" >&2; exit 1; }
# Without a change the files stay as they are. New ones with the same content would make Cargo build it and the window again.
rsync -rl --checksum --delete "$out.new/" "$out/"; rm -r "$out.new"; p=$out/gpui_platform_apple
x=${ICEPICK_MACOS_XBUILD:-$tools}
export SDKROOT=$x/sdk/MacOSX.sdk MACOSX_DEPLOYMENT_TARGET=14.0 CARGO_TARGET_DIR=$to PATH=$x/zig:$PATH
rust=$(rustc --print sysroot)
# The last three: no path of this machine goes into the program.
export RUSTFLAGS="-Clinker=$rust/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld -Clinker-flavor=ld64.lld \
  --remap-path-prefix=$reg= --remap-path-prefix=$PWD=icepick --remap-path-prefix=$rust=rust"
if [[ $profile == release && ${DO:-} != clippy ]]; then
  RUSTFLAGS+=" -Clink-arg=-dead_strip -Clink-arg=--icf=safe"
fi
# The copy above gets into the lock file, and nobody else wants it there.
cp Cargo.lock "$to/Cargo.lock.before"; trap 'mv "$to/Cargo.lock.before" Cargo.lock' EXIT
run=(zigbuild --profile "$profile"); [[ ${DO:-} == clippy ]] && run=(clippy)
cargo-zigbuild "${run[@]}" --target "$target" --config "patch.crates-io.gpui_platform_apple.path=\"$p\"" -p "$package" "$@"
