#!/usr/bin/env python3
"""Render brew-audit-ready Homebrew Formula and Cask manifests from SHA256SUMS.

Release mode (default):
  Writes icepick.rb (in Formula/ by default, or at the tap root when the target
  tap already keeps *.rb formulae at root without a Formula/ directory) and
  Casks/icepick.rb (macOS arm64 & x86_64 .dmg app + bundled CLI binary).

Dev mode (--dev):
  Writes icepick-dev.rb (macOS arm64 & x86_64 + Linux x86_64 CLI-only tarballs)
  and Casks/icepick-dev.rb (macOS arm64 & x86_64 .dmg app + bundled CLI binary).
  Both install the binary as `icepick-dev` so it never collides with `icepick`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_BASE_URL = "https://github.com/1905/icepick/releases"
HOMEPAGE = "https://github.com/1905/icepick"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_sums(text: str) -> dict[str, str]:
    """Parse a standard sha256sum / shasum file into {filename: sha256}."""
    sums: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line {lineno}: {raw!r}")
        digest, filename = parts[0].lower(), parts[1].lstrip("*").strip()
        if not SHA256_RE.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 digest on line {lineno}: {digest!r}")
        if not filename:
            raise ValueError(f"Missing filename on line {lineno}: {raw!r}")
        sums[filename] = digest
    return sums


def require_sum(sums: dict[str, str], filename: str) -> str:
    if filename not in sums:
        raise ValueError(f"Required artifact missing from SHA256SUMS: {filename}")
    return sums[filename]


def render_formula(version: str, sums: dict[str, str], base_url: str | None = None) -> str:
    """Render Formula/icepick.rb for release builds."""
    base = (base_url or f"{DEFAULT_BASE_URL}/download/v{version}").rstrip("/")
    mac_arm = f"icepick-cli-{version}-mac-arm64.tar.gz"
    mac_intel = f"icepick-cli-{version}-mac-x86_64.tar.gz"
    linux_intel = f"icepick-cli-{version}-linux-x86_64.tar.gz"

    sha_mac_arm = require_sum(sums, mac_arm)
    sha_mac_intel = require_sum(sums, mac_intel)
    sha_linux_intel = require_sum(sums, linux_intel)

    return f'''class Icepick < Formula
  desc "Rent a private RTX 5090 and run an uncensored local-API LLM"
  homepage "{HOMEPAGE}"
  version "{version}"
  license "MIT"

  on_macos do
    on_arm do
      url "{base}/{mac_arm}"
      sha256 "{sha_mac_arm}"
    end

    on_intel do
      url "{base}/{mac_intel}"
      sha256 "{sha_mac_intel}"
    end
  end

  on_linux do
    on_intel do
      url "{base}/{linux_intel}"
      sha256 "{sha_linux_intel}"
    end
  end

  def install
    bin.install "icepick"
    doc.install "LICENSES.txt" if File.exist?("LICENSES.txt")
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/icepick --version")
  end
end
'''


def render_cask(version: str, sums: dict[str, str], base_url: str | None = None) -> str:
    """Render Casks/icepick.rb for release macOS disk images."""
    base = (base_url or f"{DEFAULT_BASE_URL}/download/v#{{version}}").rstrip("/")
    if base.endswith(f"/v{version}"):
        base = base[:-len(version)] + "#{version}"
    dmg_arm = f"Icepick-{version}-mac-arm64.dmg"
    dmg_intel = f"Icepick-{version}-mac-x86_64.dmg"

    sha_arm = require_sum(sums, dmg_arm)
    sha_intel = require_sum(sums, dmg_intel)

    return f'''cask "icepick" do
  arch arm: "arm64", intel: "x86_64"

  version "{version}"
  sha256 arm:   "{sha_arm}",
         intel: "{sha_intel}"

  url "{base}/Icepick-#{{version}}-mac-#{{arch}}.dmg"
  name "Icepick"
  desc "Rent a private RTX 5090 and run an uncensored local-API LLM"
  homepage "{HOMEPAGE}"

  depends_on macos: ">= :sonoma"

  app "Icepick.app"
  binary "#{{appdir}}/Icepick.app/Contents/MacOS/icepick"

  zap trash: [
    "~/Library/Application Support/Icepick",
    "~/Library/Caches/sh.icepick.app",
    "~/Library/Preferences/sh.icepick.app.plist",
    "~/Library/Saved Application State/sh.icepick.app.savedState",
  ]
end
'''


def render_dev_formula(version: str, sums: dict[str, str], base_url: str = f"{DEFAULT_BASE_URL}/download/icepick-dev") -> str:
    """Render Formula/icepick-dev.rb for dev CLI builds."""
    base = base_url.rstrip("/")
    mac_arm = f"icepick-dev-cli-{version}-mac-arm64.tar.gz"
    mac_intel = f"icepick-dev-cli-{version}-mac-x86_64.tar.gz"
    linux_intel = f"icepick-dev-cli-{version}-linux-x86_64.tar.gz"

    sha_mac_arm = require_sum(sums, mac_arm)
    sha_mac_intel = require_sum(sums, mac_intel)
    sha_linux_intel = require_sum(sums, linux_intel)

    return f'''class IcepickDev < Formula
  desc "Pre-release CLI for renting a private RTX 5090 and running an uncensored LLM"
  homepage "{HOMEPAGE}"
  version "{version}"
  license "MIT"

  on_macos do
    on_arm do
      url "{base}/{mac_arm}"
      sha256 "{sha_mac_arm}"
    end

    on_intel do
      url "{base}/{mac_intel}"
      sha256 "{sha_mac_intel}"
    end
  end

  on_linux do
    on_intel do
      url "{base}/{linux_intel}"
      sha256 "{sha_linux_intel}"
    end
  end

  def install
    bin.install "icepick" => "icepick-dev"
    doc.install "LICENSES.txt" if File.exist?("LICENSES.txt")
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/icepick-dev --version")
  end
end
'''


def render_dev_cask(version: str, sums: dict[str, str], base_url: str = f"{DEFAULT_BASE_URL}/download/icepick-dev") -> str:
    """Render Casks/icepick-dev.rb for dev macOS disk images."""
    base = base_url.rstrip("/")
    dmg_arm = f"Icepick-Dev-{version}-mac-arm64.dmg"
    dmg_intel = f"Icepick-Dev-{version}-mac-x86_64.dmg"

    sha_arm = require_sum(sums, dmg_arm)
    sha_intel = require_sum(sums, dmg_intel)

    return f'''cask "icepick-dev" do
  arch arm: "arm64", intel: "x86_64"

  version "{version}"
  sha256 arm:   "{sha_arm}",
         intel: "{sha_intel}"

  url "{base}/Icepick-Dev-#{{version}}-mac-#{{arch}}.dmg"
  name "Icepick Dev"
  desc "Pre-release app for renting a private RTX 5090 and running an uncensored LLM"
  homepage "{HOMEPAGE}"

  depends_on macos: ">= :sonoma"

  app "Icepick Dev.app"
  binary "#{{appdir}}/Icepick Dev.app/Contents/MacOS/icepick", target: "icepick-dev"

  zap trash: [
    "~/Library/Application Support/Icepick Dev",
    "~/Library/Caches/sh.icepick.app.dev",
    "~/Library/Preferences/sh.icepick.app.dev.plist",
    "~/Library/Saved Application State/sh.icepick.app.dev.savedState",
  ]
end
'''


def resolve_formula_dir(out_dir: Path, formula_dir: str | None = None) -> Path:
    """Choose Formula/ unless --formula-dir is given or out_dir already uses root-level *.rb formulae.

    Homebrew ignores root-level *.rb formulae once a Formula/ directory exists, so taps like
    1905/homebrew-tap (which keep older formulae at the repo root) must receive new formulae at root.
    """
    if formula_dir is not None:
        return out_dir if formula_dir in ("", ".") else out_dir / formula_dir
    if not (out_dir / "Formula").is_dir() and out_dir.is_dir() and any(out_dir.glob("*.rb")):
        return out_dir
    return out_dir / "Formula"


def render_to_dir(
    sums_path: Path,
    version: str,
    out_dir: Path,
    *,
    dev: bool = False,
    base_url: str | None = None,
    formula_dir: str | None = None,
) -> list[Path]:
    sums = parse_sums(sums_path.read_text(encoding="utf-8"))
    fdir = resolve_formula_dir(out_dir, formula_dir)
    written: list[Path] = []
    if dev:
        url = base_url or f"{DEFAULT_BASE_URL}/download/icepick-dev"
        formula = fdir / "icepick-dev.rb"
        cask = out_dir / "Casks" / "icepick-dev.rb"
        formula.parent.mkdir(parents=True, exist_ok=True)
        cask.parent.mkdir(parents=True, exist_ok=True)
        formula.write_text(render_dev_formula(version, sums, base_url=url), encoding="utf-8")
        cask.write_text(render_dev_cask(version, sums, base_url=url), encoding="utf-8")
        written.extend([formula, cask])
    else:
        url = base_url or f"{DEFAULT_BASE_URL}/download/v{version}"
        formula = fdir / "icepick.rb"
        cask = out_dir / "Casks" / "icepick.rb"
        formula.parent.mkdir(parents=True, exist_ok=True)
        cask.parent.mkdir(parents=True, exist_ok=True)
        formula.write_text(render_formula(version, sums, base_url=url), encoding="utf-8")
        cask.write_text(render_cask(version, sums, base_url=url), encoding="utf-8")
        written.extend([formula, cask])
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Homebrew Formula and Cask manifests from SHA256SUMS.")
    parser.add_argument("--sums", required=True, type=Path, help="Path to SHA256SUMS file")
    parser.add_argument("--version", required=True, help="Release or dev version string (e.g. 0.4.0 or 0.4.0-dev.12)")
    parser.add_argument("--out", required=True, type=Path, help="Output tap root directory")
    parser.add_argument("--dev", action="store_true", help="Render the icepick-dev Formula and Cask instead of the release ones")
    parser.add_argument("--base-url", default=None, help="Override base download URL")
    parser.add_argument(
        "--formula-dir",
        default=None,
        help="Formula directory relative to --out (e.g. '.' for tap root or 'Formula'; defaults to auto-detect)",
    )
    args = parser.parse_args(argv)

    try:
        written = render_to_dir(
            args.sums,
            args.version,
            args.out,
            dev=args.dev,
            base_url=args.base_url,
            formula_dir=args.formula_dir,
        )
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    for path in written:
        print(f"ok: wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
