# For `source`: installs Rust cross-compilation targets into an isolated ICEPICK_TOOLS cache.
tools=${ICEPICK_TOOLS:-$HOME/.cache/icepick-tools}
export RUSTUP_HOME=$tools/rustup
rust_version=$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)
rust_targets=(aarch64-apple-darwin x86_64-apple-darwin x86_64-pc-windows-gnullvm x86_64-unknown-linux-musl)
for rust_target in "${rust_targets[@]}"; do
  [[ -d $RUSTUP_HOME/toolchains/$rust_version-x86_64-unknown-linux-gnu/lib/rustlib/$rust_target ]] ||
    rustup toolchain install "$rust_version" --profile minimal -c rustfmt -c clippy -t "$(IFS=,; echo "${rust_targets[*]}")" --no-self-update
done
