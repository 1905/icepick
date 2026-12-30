## Summary
- What changed and why.

## Verification
- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --locked --workspace --all-targets -- -D warnings`
- [ ] `cargo test --locked --workspace` (Linux: with `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`)
- [ ] If `engine/` changed: `(cd engine && cargo fmt --all --check && cargo clippy --locked --workspace --all-targets -- -D warnings && cargo test --locked --workspace)`
- [ ] If `packaging/` or `site/` changed: `python3 -m unittest discover -s packaging/homebrew -p 'test_*.py'` and `python3 -m unittest discover -s site/tests -p '*_test.py'`
- [ ] If performance changed: included before/after apples-to-apples benchmark results on the same GPU & weights.
