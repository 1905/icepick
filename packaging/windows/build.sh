#!/usr/bin/env bash
# Runs Cargo for 64-bit Windows on Linux: packaging/windows/build.sh <cargo command and options>. Result: target-windows/,
# and with ICEPICK_EDITION=dev target-windows-dev/, so that neither Icepick builds over the other one.
#   packaging/windows/build.sh build --release -p icepick-app -p icepick-cli
#   packaging/windows/build.sh clippy --workspace --all-targets -- -D warnings
# The compiler for C, the linker and `windres` are LLVM with the free headers of mingw-w64: nothing from Microsoft, no license to accept.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
target=x86_64-pc-windows-gnullvm
llvm=$tools/llvm-mingw
if [[ ! -x $llvm/bin/x86_64-w64-mingw32-clang ]]; then
  name=llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64
  mkdir -p "$tools/dl"
  curl -fsSL -o "$tools/dl/$name.tar.xz" "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/$name.tar.xz"
  echo "7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be  $tools/dl/$name.tar.xz" | sha256sum -c --quiet
  tar -xf "$tools/dl/$name.tar.xz" -C "$tools" && mv "$tools/$name" "$llvm"
fi
reg=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/index.crates.io-*/ | head -1)
target_dir=target-windows; [[ ${ICEPICK_EDITION:-} == dev ]] && target_dir=target-windows-dev
export PATH=$llvm/bin:$PATH CARGO_TARGET_DIR=$PWD/$target_dir
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang
export CC_x86_64_pc_windows_gnullvm=x86_64-w64-mingw32-clang AR_x86_64_pc_windows_gnullvm=llvm-ar
# The first: no library of the compiler has to lie beside the program. The others: no path of this machine goes into it.
export RUSTFLAGS="-Ctarget-feature=+crt-static \
  --remap-path-prefix=$reg= --remap-path-prefix=$PWD=icepick --remap-path-prefix=$(rustc --print sysroot)=rust"
shaders=$PWD/packaging/windows/shaders
if [[ -f $shaders/shaders.hlsl.sha256 ]]; then
  sha256sum < "$reg/gpui_renderer_d3d11-0.3.0/src/shaders.hlsl" | cut -d' ' -f1 | cmp -s - "$shaders/shaders.hlsl.sha256" ||
    { echo "The shaders of GPUI are not those that were compiled: recompile with packaging/windows/shaders/compile.ps1 on Windows" >&2; exit 1; }
  export GPUI_SHADERS_DIR=$shaders
fi
command=$1; shift
if [[ $command == build && ${ICEPICK_EDITION:-} != dev ]]; then
  if [[ " $* " == *" --release "* || " $* " == *" --profile release "* ]]; then
    RUSTFLAGS+=" -Clink-arg=-Wl,--gc-sections"
  fi
fi
cargo "$command" --target "$target" "$@"
