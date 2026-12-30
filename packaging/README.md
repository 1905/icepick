# Packaging Icepick

Scripts in this directory build release archives and installers for macOS (Apple Silicon and Intel), Linux (`x86_64`), and Windows (`x86_64`), plus Homebrew formulas and casks.

## Prerequisites (Linux cross-build host)

- Rust toolchain matching `rust-toolchain.toml` (`packaging/tools.sh` installs cross targets into `$ICEPICK_TOOLS`, default `~/.cache/icepick-tools`).
- **macOS cross-builds (`packaging/macos/build.sh`):** Zig + `cargo-zigbuild`, a macOS 14+ SDK at `$ICEPICK_MACOS_XBUILD/sdk/MacOSX.sdk` (defaults to `$ICEPICK_TOOLS`), `llvm-otool` (`$LLVM_OTOOL` or on `PATH`), and `rcodesign` (`$RCODESIGN` or on `PATH`) for ad-hoc hardened-runtime signing (`packaging/macos/sign.sh` also accepts `ICEPICK_SIGN_COMMAND` for Developer ID signing).
- **Windows cross-builds (`packaging/windows/build.sh`):** `llvm-mingw` toolchain (`x86_64-w64-mingw32-clang`, `llvm-ar`) for `x86_64-pc-windows-gnullvm`. Precompiled D3D11 GPUI shaders live in `packaging/windows/shaders/` (recompile on Windows with `compile.ps1` only when upgrading GPUI).
- **Signed update manifests (`packaging/latest.py`):** Requires a Git tag matching `Cargo.toml` plus an Ed25519 signing key at `$ICEPICK_UPDATE_KEY (path to key.pem)` (or `ICEPICK_UPDATE_SIGN`). Without a matching tag and key, `latest.json` is emitted unsigned and ignored by the desktop auto-updater.

## Building all release packages

```sh
packaging/all.sh
```

This writes all ten desktop and CLI archives into `dist/release/`, verifies binary hygiene with `packaging/check.sh`, emits `latest.json`, copies `install-mac.sh` and `install-cli.sh`, and writes `SHA256SUMS`.

## Installers

- **macOS Desktop + CLI:**
  ```sh
  curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-mac.sh | bash
  ```
- **macOS / Linux Standalone CLI:**
  ```sh
  curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-cli.sh | bash
  ```

Both installers fetch `SHA256SUMS` over HTTPS, verify SHA-256 digests (and macOS ad-hoc code signatures) before replacing files, and leave settings and encrypted vaults untouched.

## Homebrew manifests

Generate `icepick.rb` and `Casks/icepick.rb` from a release's `SHA256SUMS`:

```sh
python3 packaging/homebrew/render.py \
  --sums dist/release/SHA256SUMS \
  --version 0.5.1 \
  --out /path/to/homebrew-tap
```

Run the renderer tests:

```sh
python3 -m unittest discover -s packaging/homebrew -p 'test_*.py'
```
