#!/usr/bin/env bash
# Makes dist/Icepick-<version>-mac-<arm64|x86_64>.dmg on Linux from the signed Icepick.app of bundle.sh: packaging/macos/dmg.sh <arm64|x86_64>.
# Who opens it sees the mountain of the website, the app, and a folder to drag it to (disk/). With ICEPICK_EDITION=dev it is Icepick Dev.
# Firefox makes its image on Linux in the same way and with the same tools: a disk with the file system of a Mac, then packed.
set -euo pipefail
cd "$(dirname "$0")/../.."
. packaging/tools.sh
. packaging/version.sh
. packaging/edition.sh
app=dist/$package-$version-mac-$1/$app_name.app; dmg=dist/$package-$version-mac-$1.dmg
[[ -d $app ]] || { echo "first: packaging/macos/bundle.sh $1" >&2; exit 1; }

if [[ ! -x $tools/bin/hfs-dmg || ! -x $tools/bin/hfsplus || ! -x $tools/bin/mkfs.hfsplus || ! -x $tools/bin/fsck.hfsplus ]]; then
  # Only tools, nothing of them is in the image. They are built in a box without network that sees only the compiler.
  commit=fa1f1561cad074f5bd75811d3914a4d6191679e1
  source=$(mktemp -d "$tools/hfs.XXXXXX"); mkdir -p "$tools/bin"
  git -C "$source" init -q; git -C "$source" fetch -q --depth 1 https://github.com/mozilla/libdmg-hfsplus "$commit"
  git -C "$source" checkout -q "$commit"
  # Two packages of the system, unpacked here and not installed. apt checks their signatures.
  (cd "$source" && apt-get download -q hfsprogs libbz2-dev > /dev/null && for deb in *.deb; do dpkg-deb -x "$deb" deb; done)
  # shellcheck disable=SC2016 # for the shell in the box
  bwrap --unshare-all --die-with-parent --clearenv --setenv PATH /usr/bin --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --tmpfs /tmp --bind "$source" /source --chdir /source sh -euc '
      cc="gcc -std=gnu11 -O2 -static -w -fno-strict-aliasing -Iincludes -Ideb/usr/include -Ldeb/usr/lib/x86_64-linux-gnu"
      rm dmg/win32test.c hdutil/win32test.c; mv hfs/hfs.c hfsplus.c
      $cc -o hfsplus hfsplus.c hfs/*.c common/*.c -lz
      $cc -o hfs-dmg dmg/*.c hfs/*.c common/*.c -lz -lbz2 -lpthread'
  mv "$source"/{hfsplus,hfs-dmg} "$source"/deb/sbin/{mkfs,fsck}.hfsplus "$tools/bin/"; rm -r "$source"
fi

work=$(mktemp -d "$PWD/dist/dmg.XXXXXX"); trap 'rm -rf "$work"' EXIT
mkdir -p "$work/in/.background"; cp -a "$app" "$work/in/"
cp packaging/macos/disk/background.png "$work/in/.background/"
cp "packaging/macos/disk/${app_name// /}.DS_Store" "$work/in/.DS_Store"
cp "$app/Contents/Resources/Icepick.icns" "$work/in/.VolumeIcon.icns"
chmod -R u=rwX,go=rX "$work/in"
disk=$work/disk.hfs
truncate -s "$(( $(du -sk --apparent-size "$work/in" | cut -f1) * 103 / 100 / 1024 + 4 ))M" "$disk"
"$tools/bin/mkfs.hfsplus" -v "$app_name" "$disk" > /dev/null
{
  "$tools/bin/hfsplus" "$disk" addall "$work/in"
  "$tools/bin/hfsplus" "$disk" symlink /Applications /Applications
  # C: this disk has a picture of its own.
  "$tools/bin/hfsplus" "$disk" attr / C
  "$tools/bin/hfs-dmg" --compression zlib build "$disk" "$work/disk.dmg"
} > "$work/said" 2>&1 || { tail -20 "$work/said" >&2; exit 1; }
# Without a Developer ID this signature opens nothing. The runner of Icepick Dev may not make one, and its image goes without.
[[ $edition == DEV ]] || packaging/macos/sign.sh dmg "$work/disk.dmg"
"$tools/bin/fsck.hfsplus" -n -f "$disk" > "$work/said" 2>&1 || { cat "$work/said" >&2; exit 1; }
python3 -I packaging/macos/dmg-check.py "$work/disk.dmg" "$work/in" "$disk" "$tools/bin/hfsplus" "$edition"
mv "$work/disk.dmg" "$dmg"
echo "$dmg, $(du -h "$dmg" | cut -f1)"
