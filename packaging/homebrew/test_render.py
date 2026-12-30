#!/usr/bin/env python3
"""Tests for packaging/homebrew/render.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import render  # noqa: E402


def fake_sha(tag: str) -> str:
    return (tag * 64)[:64]


RELEASE_SUMS = "\n".join(
    [
        f"{fake_sha('a')}  icepick-cli-0.4.0-mac-arm64.tar.gz",
        f"{fake_sha('b')}  icepick-cli-0.4.0-mac-x86_64.tar.gz",
        f"{fake_sha('c')}  icepick-cli-0.4.0-linux-x86_64.tar.gz",
        f"{fake_sha('d')}  icepick-cli-0.4.0-windows-x86_64.zip",
        f"{fake_sha('1')}  Icepick-0.4.0-mac-arm64.dmg",
        f"{fake_sha('2')}  Icepick-0.4.0-mac-x86_64.dmg",
        f"{fake_sha('3')}  Icepick-0.4.0-mac-arm64.zip",
        f"{fake_sha('4')}  latest.json",
    ]
) + "\n"

DEV_SUMS = "\n".join(
    [
        f"{fake_sha('d')}  icepick-dev-cli-0.4.0-dev.12-mac-arm64.tar.gz",
        f"{fake_sha('d')}  icepick-dev-cli-mac-arm64.tar.gz",
        f"{fake_sha('e')}  icepick-dev-cli-0.4.0-dev.12-mac-x86_64.tar.gz",
        f"{fake_sha('e')}  icepick-dev-cli-mac-x86_64.tar.gz",
        f"{fake_sha('f')}  icepick-dev-cli-0.4.0-dev.12-linux-x86_64.tar.gz",
        f"{fake_sha('f')}  icepick-dev-cli-linux-x86_64.tar.gz",
        f"{fake_sha('0')}  icepick-dev-cli-0.4.0-dev.12-windows-x86_64.zip",
        f"{fake_sha('5')}  Icepick-Dev-0.4.0-dev.12-mac-arm64.dmg",
        f"{fake_sha('5')}  Icepick-Dev-arm64.dmg",
        f"{fake_sha('6')}  Icepick-Dev-0.4.0-dev.12-mac-x86_64.dmg",
        f"{fake_sha('6')}  Icepick-Dev-x86_64.dmg",
        f"{fake_sha('6')}  Icepick-Dev.dmg",
        f"{fake_sha('8')}  Icepick-Dev-0.4.0-dev.12-mac-arm64.zip",
        f"{fake_sha('9')}  Icepick-Dev-0.4.0-dev.12-mac-x86_64.zip",
    ]
) + "\n"


class HomebrewRenderTests(unittest.TestCase):
    def check_ruby_syntax(self, path: Path) -> None:
        ruby = shutil.which("ruby")
        if ruby is None:
            return
        proc = subprocess.run([ruby, "-c", str(path)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"ruby -c failed on {path}:\n{proc.stderr}")

    def test_parse_sums_handles_valid_and_rejects_bad_lines(self) -> None:
        parsed = render.parse_sums(f"{fake_sha('a')}  foo.tar.gz\n\n{fake_sha('b')} *bar.dmg\n")
        self.assertEqual(parsed, {"foo.tar.gz": fake_sha("a"), "bar.dmg": fake_sha("b")})
        with self.assertRaises(ValueError):
            render.parse_sums("not-a-sha  foo.tar.gz\n")
        with self.assertRaises(ValueError):
            render.parse_sums("only_one_token\n")

    def test_release_generates_formula_and_cask_with_exact_urls_and_shas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_file = root / "SHA256SUMS"
            sums_file.write_text(RELEASE_SUMS, encoding="utf-8")
            out_dir = root / "tap"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    "--sums",
                    str(sums_file),
                    "--version",
                    "0.4.0",
                    "--out",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            formula_path = out_dir / "Formula" / "icepick.rb"
            cask_path = out_dir / "Casks" / "icepick.rb"
            self.assertTrue(formula_path.is_file())
            self.assertTrue(cask_path.is_file())
            self.assertFalse((out_dir / "Formula" / "icepick-dev.rb").exists())
            self.assertFalse((out_dir / "Casks" / "icepick-dev.rb").exists())

            formula = formula_path.read_text(encoding="utf-8")
            for snippet in [
                "class Icepick < Formula",
                'version "0.4.0"',
                'license "MIT"',
                'url "https://github.com/1905/icepick/releases/download/v0.4.0/icepick-cli-0.4.0-mac-arm64.tar.gz"',
                f'sha256 "{fake_sha("a")}"',
                'url "https://github.com/1905/icepick/releases/download/v0.4.0/icepick-cli-0.4.0-mac-x86_64.tar.gz"',
                f'sha256 "{fake_sha("b")}"',
                'url "https://github.com/1905/icepick/releases/download/v0.4.0/icepick-cli-0.4.0-linux-x86_64.tar.gz"',
                f'sha256 "{fake_sha("c")}"',
                'bin.install "icepick"',
                'assert_match version.to_s, shell_output("#{bin}/icepick --version")',
            ]:
                self.assertIn(snippet, formula)

            cask = cask_path.read_text(encoding="utf-8")
            for snippet in [
                'cask "icepick" do',
                'arch arm: "arm64", intel: "x86_64"',
                'version "0.4.0"',
                f'arm:   "{fake_sha("1")}"',
                f'intel: "{fake_sha("2")}"',
                'url "https://github.com/1905/icepick/releases/download/v#{version}/Icepick-#{version}-mac-#{arch}.dmg"',
                'app "Icepick.app"',
                'binary "#{appdir}/Icepick.app/Contents/MacOS/icepick"',
                "zap trash: [",
                '"~/Library/Application Support/Icepick"',
                '"~/Library/Preferences/sh.icepick.app.plist"',
            ]:
                self.assertIn(snippet, cask)

            self.check_ruby_syntax(formula_path)
            self.check_ruby_syntax(cask_path)

    def test_dev_generates_non_colliding_dev_formula_and_cask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_file = root / "SHA256SUMS"
            sums_file.write_text(DEV_SUMS, encoding="utf-8")
            out_dir = root / "tap"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    "--sums",
                    str(sums_file),
                    "--version",
                    "0.4.0-dev.12",
                    "--out",
                    str(out_dir),
                    "--dev",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            formula_path = out_dir / "Formula" / "icepick-dev.rb"
            cask_path = out_dir / "Casks" / "icepick-dev.rb"
            self.assertTrue(formula_path.is_file())
            self.assertTrue(cask_path.is_file())
            self.assertFalse((out_dir / "Formula" / "icepick.rb").exists())
            self.assertFalse((out_dir / "Casks" / "icepick.rb").exists())

            formula = formula_path.read_text(encoding="utf-8")
            # Each processor has its own address, with the checksum of that file right below it.
            for cpu, artifact, sha in [
                ("on_arm", "mac-arm64", "d"),
                ("on_intel", "mac-x86_64", "e"),
                ("on_intel", "linux-x86_64", "f"),
            ]:
                self.assertIn(
                    f"    {cpu} do\n"
                    f'      url "https://github.com/1905/icepick/releases/download/icepick-dev/icepick-dev-cli-0.4.0-dev.12-{artifact}.tar.gz"\n'
                    f'      sha256 "{fake_sha(sha)}"\n'
                    "    end\n",
                    formula,
                )
            for snippet in [
                "class IcepickDev < Formula",
                'version "0.4.0-dev.12"',
                'license "MIT"',
                'bin.install "icepick" => "icepick-dev"',
                'assert_match version.to_s, shell_output("#{bin}/icepick-dev --version")',
            ]:
                self.assertIn(snippet, formula)
            self.assertNotIn('bin.install "icepick"\n', formula)

            cask = cask_path.read_text(encoding="utf-8")
            for snippet in [
                'cask "icepick-dev" do',
                'arch arm: "arm64", intel: "x86_64"',
                'version "0.4.0-dev.12"',
                f'arm:   "{fake_sha("5")}"',
                f'intel: "{fake_sha("6")}"',
                'url "https://github.com/1905/icepick/releases/download/icepick-dev/Icepick-Dev-#{version}-mac-#{arch}.dmg"',
                'name "Icepick Dev"',
                'app "Icepick Dev.app"',
                'binary "#{appdir}/Icepick Dev.app/Contents/MacOS/icepick", target: "icepick-dev"',
                "zap trash: [",
                '"~/Library/Application Support/Icepick Dev"',
                '"~/Library/Caches/sh.icepick.app.dev"',
                '"~/Library/Preferences/sh.icepick.app.dev.plist"',
                '"~/Library/Saved Application State/sh.icepick.app.dev.savedState"',
            ]:
                self.assertIn(snippet, cask)
            # `brew uninstall --zap icepick-dev` must leave the files of Icepick alone.
            self.assertNotIn('Application Support/Icepick"', cask)
            self.assertNotRegex(cask, r"sh\.icepick\.app(?!\.dev)")

            self.check_ruby_syntax(formula_path)
            self.check_ruby_syntax(cask_path)

    def test_root_tap_layout_is_preserved_without_creating_formula_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_file = root / "SHA256SUMS"
            sums_file.write_text(DEV_SUMS, encoding="utf-8")
            out_dir = root / "tap"
            out_dir.mkdir()
            (out_dir / "other.rb").write_text("class Other < Formula\nend\n", encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    "--sums",
                    str(sums_file),
                    "--version",
                    "0.4.0-dev.12",
                    "--out",
                    str(out_dir),
                    "--dev",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((out_dir / "icepick-dev.rb").is_file())
            self.assertTrue((out_dir / "Casks" / "icepick-dev.rb").is_file())
            self.assertFalse((out_dir / "Formula").exists())
            self.check_ruby_syntax(out_dir / "icepick-dev.rb")

    def test_explicit_formula_dir_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_file = root / "SHA256SUMS"
            sums_file.write_text(RELEASE_SUMS, encoding="utf-8")
            out_dir = root / "tap"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    "--sums",
                    str(sums_file),
                    "--version",
                    "0.4.0",
                    "--out",
                    str(out_dir),
                    "--formula-dir",
                    ".",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((out_dir / "icepick.rb").is_file())
            self.assertFalse((out_dir / "Formula").exists())
            self.check_ruby_syntax(out_dir / "icepick.rb")

    def test_missing_artifact_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_file = root / "SHA256SUMS"
            sums_file.write_text(f"{fake_sha('a')}  only-one.tar.gz\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "render.py"),
                    "--sums",
                    str(sums_file),
                    "--version",
                    "0.4.0",
                    "--out",
                    str(root / "out"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing from SHA256SUMS", proc.stderr)


if __name__ == "__main__":
    unittest.main()
