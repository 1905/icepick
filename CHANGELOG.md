# Changelog

## Unreleased

- The slim macOS sidebar clears all three window buttons. Licenses opens through the same system handler as other files.
- When two GPUs are running, Quit names the provider it will stop and warns separately about the GPU that keeps billing.
- Start GPU responds to the first click after a failed rental is dismissed, even if confirmation arrives late.
- Release checks now stop if a binary scan fails.
- Updated the `geticepick.app` 1200×630 Open Graph social preview banner (`site/landing/og.png`).
- The production landing site points to `https://geticepick.app/` and bundles a Cloudflare Pages Worker (`site/pages_worker.js`) that verifies the Ed25519-signed `latest.json` release manifest and automatically keeps download links, version badge, and JSON-LD synced to the latest GitHub Release.
- The landing page prepares graphics while generating particles and skips drawing invisible particles.

## 0.5.1 (2026-12-30)

First open-source monorepo release under the MIT License, unifying the native GPUI desktop app, CLI, GPU pod runtime (`0.5.8` / `0.5.8-ampere-ada`), custom `llama.cpp` engine fork, cross-platform packaging, and static landing site.

- **Native GPUI desktop app & CLI:** Collapsible sidebar (`Dashboard`, `Market`, `Connect`, `Stats`, `Settings`), live token-speed particle canvas, floating Model and 4-column GPU pickers, live 3-node SSH/VPN routing view, OpenCode one-click integration, and full CLI parity (`connect`, `up`, `down`, `status`, `key`, `serve`, `mcp`, `stats`, `offers`, `config`).
- **Custom CUDA & server engine (`0.5.8` / `0.5.8-ampere-ada`):** Runs across Blackwell (`sm_120`: RTX 5090, RTX PRO 4500, RTX PRO 4000), Ada (`sm_89`: RTX 4090), and Ampere (`sm_86`: RTX 3090), reaching up to **666 tok/s** peak (**600 tok/s** sustained) on Qwen4 Heretic and **510 tok/s** on Muse Glimmer (up to **20.9×** faster whole-file edits vs stock `llama.cpp`).
- **Private & cost-aware by default:** Ephemeral SSH-only pod tunnels, local `0600`/ACL ChaCha20-Poly1305 encrypted vault for provider keys, optional GPU SOCKS5 VPN, optional daily/monthly spending caps and idle auto-stop, and SHA-256 verified weights and pod layers.
- **GitHub Releases distribution:** Desktop/CLI downloads, install scripts, Homebrew renderer, and Ed25519-signed desktop updates target GitHub Releases directly.
