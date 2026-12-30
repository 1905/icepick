#!/usr/bin/env bash
# Makes dist/<icepick-cli|icepick-dev-cli>-<version>-windows-x86_64.zip on Linux, for 64-bit Windows 10 22H2 and newer.
# Standalone CLI only (no GUI app).
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/version.sh
. packaging/edition.sh
target=x86_64-pc-windows-gnullvm
if [[ $edition == DEV ]]; then
  target_dir=target-windows-dev profile=quick zip_level=-1
else
  target_dir=target-windows profile=release zip_level=-9
fi
packaging/windows/build.sh build --profile "$profile" --locked -p icepick-cli
. packaging/tools.sh

name=$cli_pkg-$version-windows-x86_64
to=$PWD/dist/$name
rm -rf "$to" "$to.zip"
mkdir -p "$to"
cp "$target_dir/$target/$profile/icepick.exe" "$to/"
python3 packaging/licenses/make.py "$target" "$to/LICENSES.txt" icepick-cli

read=$tools/llvm-mingw/bin/llvm-readobj
# Everything else that it needs must be there on each Windows 10. A new name here is a new wish to the user.
allowed='^(advapi32|bcrypt|bcryptprimitives|combase|comctl32|coremessaging|crypt32|d2d1|d3d11|dcomp|dwmapi|dwrite|dxgi|gdi32|icuuc|imm32|kernel32|ntdll|ole32|oleaut32|powrprof|propsys|rpcrt4|secur32|shcore|shell32|shlwapi|uiautomationcore|user32|userenv|uxtheme|version|winmm|ws2_32|api-ms-win-[a-z0-9-]*)\.dll$'
bin=$to/icepick.exe
[[ $(file -b "$bin") == PE32+*x86-64* ]] || { echo "FAILED: icepick is not for 64-bit Windows" >&2; exit 1; }
# Into variables: `grep -q` closes the pipe early, and that counts as an error here.
head=$("$read" --file-headers "$bin"); [[ $head == *IMAGE_SUBSYSTEM_WINDOWS_CUI* ]] || { echo "FAILED: icepick is not a console program" >&2; exit 1; }
parts=$("$read" --coff-resources "$bin"); [[ $parts == *GROUP_ICON* && $parts == *VERSIONINFO* ]] || { echo "FAILED: icepick has no icon or no version" >&2; exit 1; }
said=$(strings -el "$bin" | grep -A1 '^ProductVersion$' | tail -1); [[ $said == "$version" ]] || { echo "FAILED: icepick calls itself $said" >&2; exit 1; }
foreign=$("$read" --coff-imports "$bin" | sed -n 's/^  Name: //p' | tr 'A-Z' 'a-z' | grep -vE "$allowed" | sort -u || true)
[[ -z $foreign ]] || { echo "FAILED: libraries that Windows may not have: $foreign" >&2; exit 1; }
packaging/check.sh "$bin" 'Icepick is running. Press Ctrl+C to stop this process'

(cd "$PWD/dist" && zip "$zip_level" -qr "$name.zip" "$name")
echo "ok: $name.zip, $(du -h "$to.zip" | cut -f1), Windows x86_64 standalone CLI"
