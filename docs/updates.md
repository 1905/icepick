# App Updates

Icepick's desktop app checks for updates at launch and once per hour while open. When a newer release is available, it downloads the package in the background, verifies both the Ed25519 signature and SHA-256 checksum, and applies the update on the next restart. You can switch automatic installs off in **Settings → General** (or `icepick config --auto-update off`).

Only the desktop bundles (`icepick-app` + `icepick`) self-update. Standalone CLI installs update via `install-cli.sh`, `brew upgrade`, or manual download from [GitHub Releases](https://github.com/1905/icepick/releases).

## Safety guarantees

- **Active GPU protection:** No files are replaced while a rented GPU session is active or while another `icepick` command (`serve`, `mcp`, etc.) is running.
- **Atomic rollback:** Both `icepick-app` and `icepick` update together. If the new version fails its startup check, Icepick restores the previous version automatically and skips the broken version.
- **No elevated privileges:** Icepick never prompts for administrator credentials. On macOS, keep `Icepick.app` in `/Applications` or `~/Applications` (not `Downloads`, where macOS runs apps from a read-only translocated path).
- **Zero user data touched:** Settings, encrypted provider keys, and usage history stay intact across updates.

## Network requests & verification

Update checks send only `User-Agent: icepick` with no device ID, OS version, or telemetry.

| Source | Purpose |
|---|---|
| `https://github.com/1905/icepick/releases/latest/download/latest.json` | Signed release manifest checked hourly by the desktop app |
| `https://github.com/1905/icepick/releases/latest/download/<package>` | Platform archive downloaded only when a newer signed version exists |
| `https://huggingface.co/the1905/icepick-core` | Content-addressed pod engine manifests & layers (SHA-256 verified at every GPU start) |

Redirects during update downloads are restricted strictly to HTTPS on `github.com`, `objects.githubusercontent.com`, and `release-assets.githubusercontent.com`. Every manifest must pass Ed25519 verification against the public key embedded in `crates/update/src/key.pub`, and every downloaded archive must match its exact declared byte length and SHA-256 digest before extraction.
