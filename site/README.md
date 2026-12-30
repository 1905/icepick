# Icepick Static Landing Site

Zero-dependency static site generator and verification suite for Icepick's landing page.

## Build locally

```sh
python3 site/build.py production --offline --latest site/tests/latest.json --out site/dist
```

Pass `--version <X.Y.Z>` (or run without `--offline` when `1905/icepick` has a published release) to resolve live release URLs from GitHub Releases (`1905/icepick`).

## Tests

```sh
python3 -m unittest discover -s site/tests -p '*_test.py'
```

## Notes

- Benchmark datasets live in `site/landing/muse.json` (RTX 5090 paired head-to-head vs default `llama.cpp 0376b39f9`, Dec 26, 2026) and `site/config/hardware.json` (five measured NVIDIA GPUs, Dec 26–28, 2026).
- `site/config/production.json` targets full GitHub Releases (`v{version}`); `site/config/staging.json` targets pre-release `icepick-dev` builds.
- Web fonts in `site/fonts/` are licensed under SIL OFL 1.1 (see `site/fonts/LICENSES.md`). `site/build.py` verifies SHA-256 digests of `site/fonts/cut/` against `site/fonts/cut/fonts.json`.

- Public production hosting lives at `https://geticepick.app/`. Public root deploys via `site/deploy_pages.py` bundle `site/pages_worker.js` (`_worker.js` + `_routes.json`), which verifies the Ed25519 signature of `latest.json` from GitHub Releases and automatically updates versioned download links, version badge, and JSON-LD when newer releases ship.
