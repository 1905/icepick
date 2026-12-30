#!/bin/bash
# Installs the newest Icepick CLI on macOS or Linux, or updates it:
#   curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-cli.sh | bash
# Standalone CLI only (no GUI app). Verifies SHA-256 (and codesign on macOS). Settings and keys are not touched.
set -euo pipefail

# Release edition and GitHub Releases path segment.
app="Icepick"
cli_pkg="icepick-cli"
bin_name="icepick"
folder="latest/download"

die() { echo "$*" >&2; exit 1; }

main() {
  local from="https://github.com/1905/icepick/releases/$folder" os cpu bin_dir archive extracted dest staging
  case "$(uname -s)" in
    Darwin)
      os="mac"
      cpu=$(uname -m)
      # A terminal under Rosetta says x86_64 on a Mac with Apple silicon.
      [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" = 1 ] && cpu=arm64
      case $cpu in arm64 | x86_64) ;; *) die "No $app CLI for this processor: $cpu" ;; esac
      ;;
    Linux)
      os="linux"
      cpu=$(uname -m)
      case $cpu in x86_64 | amd64) cpu=x86_64 ;; *) die "No $app CLI for this processor: $cpu (Linux supports x86_64)" ;; esac
      ;;
    *)
      die "Unsupported OS: $(uname -s). Use macOS or Linux."
      ;;
  esac

  if [ -n "${ICEPICK_BIN_DIR:-}" ]; then
    bin_dir="$ICEPICK_BIN_DIR"
    mkdir -p "$bin_dir" || die "Could not create $bin_dir."
  elif [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
    bin_dir="/usr/local/bin"
  else
    bin_dir="$HOME/.local/bin"
    mkdir -p "$bin_dir" || die "Could not create $bin_dir."
  fi
  [ -w "$bin_dir" ] || die "You may not write to $bin_dir. Set ICEPICK_BIN_DIR to a writable directory."

  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  get() { curl -fsSL --proto =https --retry 3 -o "$tmp/$1" "$from/$1" </dev/null || die "The download did not work. Nothing was changed."; }

  echo "Downloading $app CLI for $os-$cpu ..."
  get SHA256SUMS
  # Match the versioned CLI tarball so convenience aliases are ignored.
  archive=$(sed -n "s/^[0-9a-f]*  \($cli_pkg-[0-9][^ ]*-$os-$cpu\.tar\.gz\)\$/\1/p" "$tmp/SHA256SUMS" | head -n 1)
  [ -n "$archive" ] || die "There is no $app CLI for $os-$cpu."
  get "$archive"

  if [ "$os" = "mac" ]; then
    (cd "$tmp" && grep -F "  $archive" SHA256SUMS | shasum -a 256 -c - >/dev/null) || die "The download is damaged. Nothing was changed."
  else
    (cd "$tmp" && grep -F "  $archive" SHA256SUMS | sha256sum -c - >/dev/null) || die "The download is damaged. Nothing was changed."
  fi

  mkdir -p "$tmp/new"
  tar xzf "$tmp/$archive" -C "$tmp/new"
  extracted="$tmp/new/${archive%.tar.gz}/icepick"
  [ -f "$extracted" ] || die "Archive is missing the icepick binary. Nothing was changed."
  chmod 755 "$extracted"

  if [ "$os" = "mac" ]; then
    codesign --verify --strict "$extracted" || die "The binary is damaged. Nothing was changed."
    xattr -d com.apple.quarantine "$extracted" 2>/dev/null || true
  fi

  dest="$bin_dir/$bin_name"
  staging="$bin_dir/.$bin_name.tmp.$$"
  cp "$extracted" "$staging"
  chmod 755 "$staging"
  mv -f "$staging" "$dest"

  "$dest" --version || die "$app CLI is in $dest, but it does not run here."
  echo "Installed $app CLI to $dest"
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
}

main "$@"
