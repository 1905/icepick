#!/usr/bin/env bash
# Makes dist/<icepick|icepick-dev>-<version>-linux-x86_64.tar.gz on a Linux build host. It has the folders of ~/.local, so this installs it:
#   tar xzf icepick-….tar.gz -C ~/.local --strip-components=1
# Icepick Dev needs a folder of its own if Icepick is there too: the programs in `bin` have the same names.
# the Linux build host has glibc 2.35, so it runs on Ubuntu 22.04, Debian 12, Fedora 36 and newer.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/version.sh
. packaging/edition.sh
if [[ $edition == DEV ]]; then
  target_dir=target-linux-dev profile=quick gzip_level=-1
else
  target_dir=target-linux profile=release gzip_level=-9
fi
reg=$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/index.crates.io-*/ | head -1)
export CARGO_TARGET_DIR=$PWD/$target_dir
export RUSTFLAGS="--remap-path-prefix=$reg= --remap-path-prefix=$PWD=icepick --remap-path-prefix=$(rustc --print sysroot)=rust"
if [[ $edition == DEV ]]; then
  cargo build --profile quick --locked -p icepick-app -p icepick-cli
else
  RUSTFLAGS+=" -Clink-arg=-Wl,--gc-sections -Clink-arg=-Wl,--icf=safe -Clink-arg=-Wl,--as-needed"
  # Build separately in release so GPUI's default `image` features do not unify into `icepick`.
  cargo build --release --locked -p icepick-app
  cargo build --release --locked -p icepick-cli
fi

package=$edition_id-$version-linux-x86_64; to=dist/$package; rm -rf "$to" "$to.tar.gz"
# The window, and `icepick` for the terminal and for agents.
for name in icepick-app icepick; do install -D -m 755 "$target_dir/$profile/$name" "$to/bin/$name"; done
# For Icepick this changes nothing.
entry=$to/share/applications/$edition_id.desktop
sed "s/^Name=Icepick\$/Name=$app_name/; s/^Icon=icepick\$/Icon=$edition_id/; s/^StartupWMClass=icepick\$/StartupWMClass=$edition_id/" \
  packaging/linux/icepick.desktop | install -D -m 644 /dev/stdin "$entry"
[[ $(grep -cxE "Name=$app_name|Icon=$edition_id|StartupWMClass=$edition_id" "$entry") == 3 ]] ||
  { echo "FAILED: icepick.desktop has changed, look at this script" >&2; exit 1; }
install -D -m 644 packaging/icon/icepick.png "$to/share/icons/hicolor/256x256/apps/$edition_id.png"
# The app opens it from the settings. It fails if a part has a license that nobody has allowed.
mkdir -p "$to/share/licenses/$edition_id"
python3 packaging/licenses/make.py x86_64-unknown-linux-gnu "$to/share/licenses/$edition_id/LICENSES.txt"

says "$to/bin/icepick-app"; says "$to/bin/icepick"
# Everything else that it needs must be there on each desktop. A new name here is a new wish to the user.
allowed='^(libxcb|libxkbcommon|libxkbcommon-x11|libgcc_s|libm|libc|ld-linux-x86-64)\.so'
for name in icepick-app icepick; do
  bin=$to/bin/$name
  [[ $(file -b "$bin") == ELF\ 64-bit\ LSB*x86-64* ]] || { echo "FAILED: $name is not for x86-64" >&2; exit 1; }
  foreign=$(readelf -d "$bin" | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p' | grep -vE "$allowed" || true)
  [[ -z $foreign ]] || { echo "FAILED: libraries that a desktop may not have: $foreign" >&2; exit 1; }
  newest=$(readelf -V "$bin" | grep -o 'GLIBC_2\.[0-9]*' | sort -Vu | tail -1)
  [[ $(printf '%s\nGLIBC_2.35\n' "$newest" | sort -V | tail -1) == GLIBC_2.35 ]] || { echo "FAILED: needs $newest" >&2; exit 1; }
done
packaging/check.sh "$to/bin/icepick-app" 'Icepick cannot start'
packaging/check.sh "$to/bin/icepick" 'Icepick is running. Press Ctrl+C to stop this process'
GZIP=$gzip_level tar czf "$to.tar.gz" -C dist --owner=0 --group=0 "$package"
echo "ok: $package.tar.gz, $(du -h "$to.tar.gz" | cut -f1), runs with glibc 2.35 and newer"
