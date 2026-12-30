#!/usr/bin/env bash
# Makes dist/<icepick|icepick-dev>-<version>-windows-x86_64.zip on Linux, for 64-bit Windows 10 22H2 and newer. Unpack it anywhere.
# It is not signed: Windows warns before the first start. For other people it needs a certificate, which is a step of its own.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/version.sh
. packaging/edition.sh
target=x86_64-pc-windows-gnullvm
if [[ $edition == DEV ]]; then
  target_dir=target-windows-dev profile=quick zip_level=-1
  packaging/windows/build.sh build --profile quick --locked -p icepick-app -p icepick-cli
else
  target_dir=target-windows profile=release zip_level=-9
  # Build separately in release so GPUI's default `image` features do not unify into `icepick`.
  packaging/windows/build.sh build --release --locked -p icepick-app
  packaging/windows/build.sh build --release --locked -p icepick-cli
fi
. packaging/tools.sh

package=$edition_id-$version-windows-x86_64; to=dist/$package; rm -rf "$to" "$to.zip"; mkdir -p "$to"
# The window, and `icepick` for the terminal and for agents.
programs=(icepick-app icepick)
for name in "${programs[@]}"; do cp "$target_dir/$target/$profile/$name.exe" "$to/"; done
# The app opens it from the settings. It fails if a part has a license that nobody has allowed.
python3 packaging/licenses/make.py "$target" "$to/LICENSES.txt"

read=$tools/llvm-mingw/bin/llvm-readobj
declare -A kind=([icepick-app]=IMAGE_SUBSYSTEM_WINDOWS_GUI [icepick]=IMAGE_SUBSYSTEM_WINDOWS_CUI)
# Everything else that it needs must be there on each Windows 10 (icuuc since version 1703). A new name here is a new wish to the user.
allowed='^(advapi32|bcrypt|bcryptprimitives|combase|comctl32|coremessaging|crypt32|d2d1|d3d11|dcomp|dwmapi|dwrite|dxgi|gdi32|icuuc|imm32|kernel32|ntdll|ole32|oleaut32|powrprof|propsys|rpcrt4|secur32|shcore|shell32|shlwapi|uiautomationcore|user32|userenv|uxtheme|version|winmm|ws2_32|api-ms-win-[a-z0-9-]*)\.dll$'
for name in "${programs[@]}"; do
  bin=$to/$name.exe
  [[ $(file -b "$bin") == PE32+*x86-64* ]] || { echo "FAILED: $name is not for 64-bit Windows" >&2; exit 1; }
  # Into variables: `grep -q` closes the pipe early, and that counts as an error here.
  head=$("$read" --file-headers "$bin"); [[ $head == *"${kind[$name]}"* ]] || { echo "FAILED: $name opens a black window, or none in a terminal" >&2; exit 1; }
  parts=$("$read" --coff-resources "$bin"); [[ $parts == *GROUP_ICON* && $parts == *VERSIONINFO* ]] || { echo "FAILED: $name has no icon or no version" >&2; exit 1; }
  said=$(strings -el "$bin" | grep -A1 '^ProductVersion$' | tail -1); [[ $said == "$version" ]] || { echo "FAILED: $name calls itself $said" >&2; exit 1; }
  foreign=$("$read" --coff-imports "$bin" | sed -n 's/^  Name: //p' | tr 'A-Z' 'a-z' | grep -vE "$allowed" | sort -u || true)
  [[ -z $foreign ]] || { echo "FAILED: libraries that Windows may not have: $foreign" >&2; exit 1; }
done
# Without the shaders the window stays empty. A build for a test can be without them, a package never.
[[ $(grep -c DXBC "$to/icepick-app.exe") -gt 0 ]] || { echo "FAILED: no shaders in icepick-app" >&2; exit 1; }
packaging/check.sh "$to/icepick-app.exe" 'Icepick cannot start'
packaging/check.sh "$to/icepick.exe" 'Icepick is running. Press Ctrl+C to stop this process'
(cd dist && zip "$zip_level" -qr "$package.zip" "$package")
echo "ok: $package.zip, $(du -h "$to.zip" | cut -f1), unpacked $(du -sh "$to" | cut -f1)"
