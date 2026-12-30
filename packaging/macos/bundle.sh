#!/usr/bin/env bash
# Makes Icepick.app and a zip of it on Linux, for Macs with system 14 or newer: packaging/macos/bundle.sh <arm64|x86_64>.
# With ICEPICK_EDITION=dev it is Icepick Dev.app, see ICEPICK_EDITION=dev.
# Two packages, because both processors in one would double the download: arm64 is Apple silicon, x86_64 is Intel.
# The signature is ad hoc, see sign.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
. packaging/version.sh
. packaging/edition.sh
arch=$1; folder=aarch64; [[ $arch == arm64 ]] || folder=$arch
# The system takes only numbers here: 0.3.0-rc.1 is 0.3.0. Icepick Dev shows its number beside it.
numbers=${version%%-*} build=${version%%-*}
if [[ $edition == DEV ]]; then
  built=target-mac-dev/$folder-apple-darwin/quick icon=IcepickDev.icns build=$ICEPICK_NUMBER
  packaging/macos/build.sh "$arch" icepick-app -p icepick-cli
else
  built=target-mac/$folder-apple-darwin/release icon=Icepick.icns
  packaging/macos/build.sh "$arch" icepick-app
  packaging/macos/build.sh "$arch" icepick-cli
fi

to=$PWD/dist/$package-$version-mac-$arch; app=$to/$app_name.app; rm -rf "$to" "$to.zip"; mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
# The window, and `icepick` for the terminal and for agents.
programs=(icepick-app icepick)
for name in "${programs[@]}"; do install -m 755 "$built/$name" "$app/Contents/MacOS/"; done
sed "s/@VERSION@/$numbers/; s/@BUILD@/$build/; s/@NAME@/$app_name/; s/@ID@/$bundle_id/" packaging/macos/Info.plist > "$app/Contents/Info.plist"
# With this key everything that the app writes would be marked as "from the internet", also the next version that it installs.
if grep -q LSFileQuarantineEnabled "$app/Contents/Info.plist"; then echo "FAILED: a self-update would be blocked by macOS" >&2; exit 1; fi
printf 'APPL????' > "$app/Contents/PkgInfo"
cp "packaging/icon/$icon" "$app/Contents/Resources/Icepick.icns"
# The app opens it from the settings, and the About window says so. It fails if a part has a license that nobody has allowed.
python3 packaging/licenses/make.py "$folder-apple-darwin" "$app/Contents/Resources/LICENSES.txt"
cp packaging/macos/Credits.html "$app/Contents/Resources/"

packaging/macos/sign.sh app "$app"
# A picture of the signature, not a proof: only a Mac can check it.
rcodesign=${RCODESIGN:-$(command -v rcodesign || echo "${ICEPICK_TOOLS:-$HOME/.cache/icepick-tools}/bin/rcodesign")}
for name in "${programs[@]}"; do
  "$rcodesign" print-signature-info "$app/Contents/MacOS/$name" | grep -E 'flags: .*ADHOC.*RUNTIME' | sort -u ||
    { echo "FAILED: $name has no signature with hardened runtime" >&2; exit 1; }
done

otool=${LLVM_OTOOL:-$(command -v llvm-otool || echo /usr/lib/llvm-14/bin/llvm-otool)}
for name in "${programs[@]}"; do
  bin=$app/Contents/MacOS/$name
  [[ $(file -b "$bin") == *"Mach-O 64-bit $arch executable"* ]] || { echo "FAILED: $name is not for $arch" >&2; exit 1; }
  # Into a variable: `grep -q` closes the pipe early, and that counts as an error here.
  commands=$("$otool" -l "$bin"); [[ $commands == *"minos 14.0"* ]] || { echo "FAILED: $name needs another system" >&2; exit 1; }
  foreign=$("$otool" -L "$bin" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/Library/)' || true)
  [[ -z $foreign ]] || { echo "FAILED: libraries that a Mac does not have: $foreign" >&2; exit 1; }
done
packaging/check.sh "$app/Contents/MacOS/icepick-app" 'Icepick cannot start'
packaging/check.sh "$app/Contents/MacOS/icepick" 'Icepick is running. Press Ctrl+C to stop this process'
zip_level=-9
if [[ $edition == DEV ]]; then zip_level=-1; fi
(cd "$to" && zip "$zip_level" -qry "$to.zip" "$app_name.app")
echo "$to.zip, $(du -h "$to.zip" | cut -f1), unpacked $(du -sh "$app" | cut -f1)"
