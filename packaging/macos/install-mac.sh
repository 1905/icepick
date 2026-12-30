#!/bin/bash
# Installs the newest Icepick on this Mac, or updates it:
#   curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-mac.sh | bash
# A browser marks what it downloads as "from the internet", and macOS then blocks an app that Apple has not checked. `curl` sets no such
# mark, so the app just opens. The checksum and the signature are checked here instead. Settings and keys are not touched.
set -euo pipefail

# Release edition and GitHub Releases path segment.
app="Icepick"
folder="latest/download"

die() { echo "$*" >&2; exit 1; }

main() {
  local from=https://github.com/1905/icepick/releases/$folder to=${ICEPICK_DIR:-/Applications} cpu zip
  [ "$(uname -s)" = Darwin ] || die "This is only for a Mac."
  cpu=$(uname -m)
  # A terminal under Rosetta says x86_64 on a Mac with Apple silicon.
  [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" = 1 ] && cpu=arm64
  case $cpu in arm64 | x86_64) ;; *) die "No $app for this processor: $cpu" ;; esac
  # Who runs one of these files, whatever name it has there. The programs of the other Icepick have the same names, and may run.
  if [ -n "$(lsof -t -- "$to/$app.app/Contents/MacOS"/* 2>/dev/null || true)" ]; then
    die "$app is running. Quit it first, then run this again."
  fi
  [ -w "$to" ] || die "You may not write to $to. Use an administrator account, or: ICEPICK_DIR=~/Applications"

  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  get() { curl -fsSL --proto =https --retry 3 -o "$tmp/$1" "$from/$1" </dev/null || die "The download did not work. Nothing was changed."; }
  echo "Downloading $app for $cpu ..."
  get SHA256SUMS
  # The folder has older packages too. This list has only the newest.
  zip=$(sed -n "s/^[0-9a-f]*  \(.*-mac-$cpu\.zip\)\$/\1/p" "$tmp/SHA256SUMS" | head -n 1)
  [ -n "$zip" ] || die "There is no $app for this processor: $cpu"
  get "$zip"
  (cd "$tmp" && awk -v f="$zip" '$2 == f { print; found=1 } END { exit !found }' SHA256SUMS | shasum -a 256 -c - >/dev/null) || die "The download is damaged. Nothing was changed."
  ditto -x -k "$tmp/$zip" "$tmp/new"
  codesign --verify --deep --strict "$tmp/new/$app.app" || die "The app is damaged. Nothing was changed."
  xattr -dr com.apple.quarantine "$tmp/new/$app.app" 2>/dev/null || true

  if [ -e "$to/$app.app" ]; then
    mv "$to/$app.app" "$tmp/old.app" || die "The old $app.app could not be moved away. Nothing was changed."
  fi
  if ! mv "$tmp/new/$app.app" "$to/$app.app"; then
    rm -rf "$to/$app.app"
    [ -e "$tmp/old.app" ] && mv "$tmp/old.app" "$to/$app.app"
    die "$app could not be installed. The old one is back."
  fi
  "$to/$app.app/Contents/MacOS/icepick" --version || die "$app is in $to, but it does not run on this Mac. It needs macOS 14 or newer."
  local bin_name="icepick" bin_dir
  [ "$app" = "Icepick Dev" ] && bin_name="icepick-dev"
  if [ -n "${ICEPICK_BIN_DIR:-}" ]; then
    bin_dir="$ICEPICK_BIN_DIR"
    mkdir -p "$bin_dir"
  elif [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
    bin_dir="/usr/local/bin"
  else
    bin_dir="$HOME/.local/bin"
    mkdir -p "$bin_dir"
  fi
  ln -sf "$to/$app.app/Contents/MacOS/icepick" "$bin_dir/$bin_name"
  echo "Linked CLI: $bin_dir/$bin_name -> $to/$app.app/Contents/MacOS/icepick"
  case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *)
      if [ "$bin_dir" = "$HOME/.local/bin" ]; then
        echo 'Add to PATH: export PATH="$HOME/.local/bin:$PATH"'
      else
        echo "Add to PATH: export PATH=\"$bin_dir:\$PATH\""
      fi
      ;;
  esac
  echo "Installed in $to. Opening it ..."
  open "$to/$app.app"
}

main "$@"
