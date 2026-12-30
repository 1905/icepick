# Contributing to Icepick

Thanks for contributing to Icepick! Icepick is MIT-licensed and organized as a single monorepo containing the native desktop app and CLI (`crates/`), the GPU pod runtime and custom `llama.cpp` fork (`engine/`), cross-platform packaging (`packaging/`), and the static site (`site/`).

## Ground rules

1. **Tests before and after every change.** Add or update unit/integration tests for every bug fix or behavior change, and run the full relevant suite before opening a pull request.
2. **No speed claims without apples-to-apples benchmarks.** Any performance change to `engine/llama.cpp` or `engine/crates/` must include before-and-after measurements on the same GPU, same weights, same prompt set, and verified output parity.
3. **Never weaken billing or safety guards.** Spending caps, idle auto-stop, multi-GPU warnings, double-click guards on paid starts, and SHA-256 / Ed25519 verification are release-critical invariants.
4. **Keep PRs focused and clean.** Avoid unrelated refactors, temporary files, or unverified claims.

## Local setup & checks

### Desktop app & CLI (root workspace)

On Linux, install the system libraries required by GPUI, font rendering, and Vulkan software rendering for headless UI tests:

```sh
sudo apt-get install -y pkg-config libasound2-dev libfontconfig1-dev libfreetype-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libxcb1-dev libxcb-render0-dev \
  libxcb-shape0-dev libxcb-xfixes0-dev libvulkan-dev mesa-vulkan-drivers
```

Preview the desktop UI offline with deterministic sample data (no provider accounts or GPU rentals required):

```sh
cargo run -p icepick-app --features demo -- --demo
```

Run all root workspace checks:

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
VK_DRIVER_FILES=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -n 1) cargo test --locked --workspace
```

### GPU pod runtime (`engine/`)

```sh
(
  cd engine
  cargo fmt --all --check
  cargo clippy --locked --workspace --all-targets -- -D warnings
  cargo test --locked --workspace
)
```

### Packaging & static site

```sh
python3 -m unittest discover -s packaging/homebrew -p 'test_*.py'
python3 -m unittest discover -s site/tests -p '*_test.py'
```

## Security reports

Do **not** open a public issue for security vulnerabilities. Follow [SECURITY.md](SECURITY.md) to report them privately via GitHub Security Advisories.
