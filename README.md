<p align="center">
  <img src="assets/banner.png" alt="Icepick — Private uncensored LLMs on rented NVIDIA GPUs, up to 666 tok/s" width="100%">
</p>

<h1 align="center">Icepick</h1>

<p align="center">
  <a href="https://geticepick.app/"><img src="https://img.shields.io/badge/website-geticepick.app-6cfcff?style=flat-square&labelColor=0d101d" alt="Website"></a>
  <a href="https://github.com/1905/icepick/actions/workflows/ci.yml"><img src="https://github.com/1905/icepick/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/1905/icepick/releases"><img src="https://img.shields.io/github/v/release/1905/icepick?label=release&color=6cfcff&labelColor=0d101d&style=flat-square" alt="Latest Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-a282ff?style=flat-square&labelColor=0d101d" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-1d2842?style=flat-square&labelColor=0d101d" alt="Platforms">
  <img src="https://img.shields.io/badge/stack-Rust%20%2B%20GPUI%20%2B%20CUDA-ffb84d?style=flat-square&labelColor=0d101d" alt="Built with Rust, GPUI, and CUDA">
</p>

<p align="center">
  <strong>Rent an NVIDIA GPU on RunPod, Vast.ai, or Lium.io (observed from $0.18/hr on RTX 3090), run uncensored Qwen4 or Muse over an encrypted SSH tunnel, and point any OpenAI-compatible coding tool at <code>http://127.0.0.1:8933/v1</code>.</strong>
</p>

<p align="center">
  <a href="https://geticepick.app/">Website</a> ·
  <a href="#install">Install</a> ·
  <a href="#supported-gpu-providers">Providers</a> ·
  <a href="#optional-gpu-vpn">GPU VPN</a> ·
  <a href="#quick-start-cli">Quick Start</a> ·
  <a href="#benchmarks-vs-stock-llamacpp">Benchmarks</a> ·
  <a href="#tested-gpus--real-world-cost">GPUs &amp; Cost</a> ·
  <a href="#monorepo-layout--building-from-source">Architecture</a> ·
  <a href="docs/limits.md">Limitations</a>
</p>

<p align="center">
  <a href="#macos-desktop--cli"><img src="https://img.shields.io/badge/Download-macOS%20(14%2B%20arm64%20%2F%20x86__64)-6cfcff?style=for-the-badge&labelColor=0d101d" alt="Install on macOS"></a>
  <a href="#linux-desktop--cli"><img src="https://img.shields.io/badge/Download-Linux%20(x86__64)-a282ff?style=for-the-badge&labelColor=0d101d" alt="Install on Linux"></a>
  <a href="#windows-desktop--cli"><img src="https://img.shields.io/badge/Download-Windows%20(10%2022H2%2B)-ffb84d?style=for-the-badge&labelColor=0d101d" alt="Install on Windows"></a>
</p>

---

## Screenshots

<p align="center">
  <img src="assets/screenshots/dashboard.png" alt="Icepick Dashboard showing Best Pick GPU selection and particle ridge hero" width="100%">
  <sub><strong>Dashboard</strong> — Best-pick GPU ranking (modeled over a 2-hour session including startup time, download fees, and host RAM preference), model selector, and today's spending bar.</sub>
</p>

<p align="center">
  <img src="assets/screenshots/dashboard-live.png" alt="Icepick Dashboard live session showing writing speed, reading speed, and 5-minute throughput chart" width="100%">
  <sub><strong>Live Session</strong> — Token-speed directional particle flow, writing/reading meters, 5-minute speed curve, reasoning effort selector, and hard-stop readout.</sub>
</p>

<details>
  <summary>More screenshots — GPU Market, Connect Circuit &amp; Spending Stats</summary>
  <br>
  <p align="center">
    <img src="assets/screenshots/market.png" alt="Icepick Market comparing live GPU offers across Lium, Vast, and RunPod" width="100%">
    <sub><strong>GPU Market</strong> — Live offers across Lium, Vast.ai, and RunPod with estimated $/1M output tokens and provider balances.</sub>
  </p>
  <br>
  <p align="center">
    <img src="assets/screenshots/connect.png" alt="Icepick Connect screen showing live SSH tunnel, GPU VPN circuit, OpenCode, and local OpenAI API" width="100%">
    <sub><strong>Connect</strong> — Live SSH &amp; GPU VPN routing circuit, one-click OpenCode setup, local OpenAI API endpoint, and SOCKS5 proxy.</sub>
  </p>
  <br>
  <p align="center">
    <img src="assets/screenshots/stats.png" alt="Icepick Stats showing daily and monthly spending caps, breakdown, and session history" width="100%">
    <sub><strong>Stats &amp; Budgets</strong> — Daily and monthly spending caps with optional auto-stop, realized $/1M tokens, and provider/GPU breakdown.</sub>
  </p>
</details>

<sub>UI screenshots are rendered directly from the native GPUI app using deterministic sample fixtures.</sub>

---

## Benchmarks vs Stock `llama.cpp`

Icepick includes a custom `llama.cpp` fork (`engine/llama.cpp`) with fused CUDA kernels, speculative decoding, GPU-resident draft/checkpoint state, and elimination of multi-second pinned-memory stalls on 24 GB hosts.

<p align="center">
  <img src="assets/token-speed.gif" alt="Real-time side-by-side token generation race: Icepick Engine vs stock llama.cpp on RTX 5090 (546 vs 192 tok/s on Python code, 2,073 vs 193 tok/s on whole-file edit)" width="100%">
  <sub><strong>Real-time token speed race (RTX 5090 · Qwen4-35B-A3B <code>UD-Q4_K_XL</code>)</strong> — Played at measured paired rates: Python code (546 vs 192 tok/s, 2.8×) and whole-file edit (2,073 vs 193 tok/s, 10.8×).</sub>
</p>

<p align="center">
  <img src="assets/benchmarks.png" alt="Icepick engine vs stock llama.cpp benchmark chart on RTX 5090 with shared 0-2200 tok/s scale" width="100%">
</p>

Paired head-to-head runs were measured on the **same NVIDIA RTX 5090 (32 GB)** across **two alternating rounds on December 26, 2026**, using **identical model weights** against default `llama.cpp` (`0376b39f9`). Displayed speedup ratios come from unrounded paired timings before rounding displayed rates. Standalone prompt throughput and follow-up latency come from separate RTX 5090 measurements noted below each table (full dataset in [`site/landing/muse.json`](site/landing/muse.json)).

### Qwen4-35B-A3B Heretic (`UD-Q4_K_XL`, up to 131K context)

| Workload | Icepick Engine | Stock `llama.cpp` | Speedup |
|---|---:|---:|---:|
| **Whole-file edit** | **2,073 tok/s** | 193 tok/s | **10.8×** |
| **Tool call** | **674 tok/s** | 193 tok/s | **3.5×** |
| **Go code** | **606 tok/s** | 189 tok/s | **3.2×** |
| **Python code** | **546 tok/s** | 192 tok/s | **2.8×** |
| **Prose** | **440 tok/s** | 189 tok/s | **2.3×** |
| **25K prompt read (paired)** | **1.22 s** | 3.30 s | **2.7×** |
| **12-step agent session (paired)** | **5.4 s** | 15.5 s | **2.9×** |

<sub>Separate RTX 5090 measurements: 21,700 tok/s standalone prompt read and 30 ms follow-up latency. Default 32 GB context starts at 65,536 tokens (configurable up to 131,072).</sub>

### Muse-Glimmer-1.5-30B (`NVFP4T`, up to 262K context)

| Workload | Icepick Engine | Stock `llama.cpp` | Speedup |
|---|---:|---:|---:|
| **Whole-file edit** | **1,852 tok/s** | 89 tok/s | **20.9×** |
| **Tool call** | **660 tok/s** | 92 tok/s | **7.2×** |
| **Python code** | **510 tok/s** | 90 tok/s | **5.7×** |
| **Go code** | **457 tok/s** | 91 tok/s | **5.0×** |
| **Prose** | **179 tok/s** | 91 tok/s | **2.0×** |
| **25K prompt read (paired)** | **2.11 s** | 3.45 s | **1.6×** |
| **12-step agent session (paired)** | **7.2 s** | 31.2 s | **4.3×** |

<sub>Separate RTX 5090 measurements: 12,100 tok/s standalone prompt read and 64 ms follow-up latency. Default 32 GB context starts at 131,072 tokens (configurable up to 262,144).</sub>

---

## Tested GPUs & Real-World Cost

Icepick ships two content-addressed CUDA engine images on [`the1905/icepick-core`](https://huggingface.co/the1905/icepick-core) (`sm_120` Blackwell and `sm_86`/`sm_89` Ampere & Ada) and automatically selects the matching binary, quantization, context cap, and host RAM check for five measured NVIDIA GPUs (rates and speeds measured December 26–28, 2026; raw table in [`site/config/hardware.json`](site/config/hardware.json)):

| GPU | VRAM | Arch | Observed Rate | Qwen4 Heretic (Code) | Qwen4 Est. `$/1M` | Muse Glimmer (Code) | Muse Est. `$/1M` |
|---|---:|---|---:|---:|---:|---:|---:|
| **RTX 5090** | 32 GB | Blackwell (`sm_120`) | $0.40–$0.69/hr | **600 tok/s** sustained (546 paired Python · 666 peak, `UD-Q4_K_XL`) | **$0.19** at $0.40/hr | **510 tok/s** (Python, `NVFP4T`) | **$0.22** at $0.40/hr |
| **RTX PRO 4500** | 32 GB | Blackwell (`sm_120`) | $0.34–$0.48/hr | **444 tok/s** (`UD-Q4_K_XL`) | **$0.21** at $0.34/hr | **275 tok/s** (Python/Rust mean, `NVFP4T`) | **$0.34** at $0.34/hr |
| **RTX 4090** | 24 GB | Ada (`sm_89`) | $0.31–$0.35/hr | **324 tok/s** (`UD-Q3_K_XL`) | **$0.27** at $0.32/hr | **313 tok/s** (code mean, `INT4-Q4_K`) | **$0.28** at $0.32/hr |
| **RTX PRO 4000** | 24 GB | Blackwell (`sm_120`) | $0.23–$0.30/hr | **314 tok/s** (`UD-Q3_K_XL`) | **$0.20** at $0.23/hr | **171 tok/s** (code mean, `NVFP4T`) | **$0.37** at $0.23/hr |
| **RTX 3090** | 24 GB | Ampere (`sm_86`) | $0.16–$0.25/hr | **264 tok/s** (`UD-Q3_K_XL`) | **$0.19** at $0.18/hr (Lium) | **260 tok/s** (Python/Rust mean, `INT4-Q4_K`) | **$0.19** at $0.18/hr (Lium) |

<sub>**How estimates work:** `Est. $/1M = hourly × 1,000,000 ÷ (3,600 × tok/s)` assuming continuous code output at the shown hourly rate (RTX 5090 Qwen4 uses 600 tok/s sustained; across 546–666 tok/s it ranges from $0.20 to $0.17/1M). Prose is slower, and startup/idle time add to your bill. **Best Pick** models a 2-hour session including startup time, download fees, and host RAM preference, picking the fastest starter within 15% of the cheapest offer. Both models support vision (13/14 questions answered accurately across 9 test screenshots on RTX 5090; see [`docs/limits.md#muse`](docs/limits.md#muse)).</sub>

---

## Supported GPU Providers

Icepick is **bring-your-own-cloud** — there is no Icepick subscription, proxy server, or markup. You connect an API key from one or more supported GPU clouds and pay the provider directly.

### How it works

1. **Connect one or more providers** in **Settings → Providers** or via `icepick connect <provider>`. Your API keys stay encrypted locally (`keys.vault`) and are never sent to the rented GPU.
2. **Compare live offers across clouds:** Icepick polls live availability and balances from every connected provider, filters out unmeasured GPUs and low-RAM hosts, and ranks the **Best Pick** by modeled 2-hour session cost (hourly rate + weight download time + host bandwidth fees + host RAM).
3. **Rent directly, stop directly:** Start **Best Pick** or choose any specific offer in **Market** (`icepick offers`). Stopping a session deletes or stops the pod directly through that provider's API.

| Provider | Payment Methods | Options | Billing &amp; Auto-Stop Notes |
|---|---|---|---|
| **[Lium.io](https://lium.io/)** | USDT, TAO, or card *(card adds 3%)* | `--max-price <USD>` hourly cap | Provider enforces the hard-stop deadline server-side. Lium pods cannot self-delete from inside the pod, so idle auto-stop requires Icepick running on an awake computer. |
| **[Vast.ai](https://cloud.vast.ai/)** | Crypto or card | `--max-price <USD>` hourly cap | Per-host download/egress fees vary (factored into Best Pick). No provider-side hard deadline — the pod agent self-stops on idle/hard-end, so check your Vast dashboard if a host hangs while Icepick is closed. |
| **[RunPod](https://www.runpod.io/)** | Crypto *(KYC required)* or card | `--cloud secure\|community` (`--runpod-cloud`) | Provider stops pods at hard-end and the pod agent stops on idle. Offers omit host RAM, so Icepick requests the required RAM when creating the pod. |

```sh
# Connect any combination of providers (keys are prompted securely or read from stdin)
icepick connect lium --max-price 0.60
icepick connect vast --max-price 0.60
icepick connect runpod --cloud community   # or --cloud secure

# Inspect connected balances, caps, and live cross-provider offers
icepick providers
icepick offers
```

---

## Install

Icepick requires OpenSSH (`ssh` and `ssh-keygen`, preinstalled on macOS and Linux; on Windows enable *Settings → Optional features → OpenSSH Client*).

### macOS (Desktop + CLI)

Requires **macOS 14 (Sonoma) or newer** (Apple Silicon or Intel). Release binaries are ad-hoc signed with hardened runtime and are not Apple-notarized yet.

- **One-line installer** (verifies `SHA256SUMS` over HTTPS and ad-hoc signature, avoids browser quarantine prompts, installs `Icepick.app` and links `icepick`):
  ```sh
  curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-mac.sh | bash
  ```
- **Homebrew:**
  ```sh
  brew install --cask 1905/tap/icepick
  ```
- **Manual DMG:** download `Icepick-<version>-mac-arm64.dmg` (Apple Silicon) or `Icepick-<version>-mac-x86_64.dmg` (Intel) from [GitHub Releases](https://github.com/1905/icepick/releases/latest). If Gatekeeper blocks first launch from a browser download, open *System Settings → Privacy & Security → Open Anyway*.

### Linux (Desktop + CLI)

Requires `x86_64` Linux with `glibc 2.35+` (Ubuntu 22.04+ or equivalent).

Download `icepick-<version>-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/1905/icepick/releases/latest), verify against `SHA256SUMS`, unpack, and run `bin/icepick-app` (GUI) or `bin/icepick` (CLI).

### Windows (Desktop + CLI)

Requires 64-bit **Windows 10 22H2 or newer**. Windows builds are currently unsigned; on first launch click *More info → Run anyway* in Windows SmartScreen (Windows Smart App Control blocks unsigned apps without that override).

Download `icepick-<version>-windows-x86_64.zip` from [GitHub Releases](https://github.com/1905/icepick/releases/latest), verify against `SHA256SUMS`, extract to a permanent folder, and run `icepick-app.exe` or `icepick.exe`.

### Standalone CLI Only (macOS & Linux)

```sh
curl -fsSL https://github.com/1905/icepick/releases/latest/download/install-cli.sh | bash
```

Or via Homebrew:

```sh
brew install 1905/tap/icepick
```

<sub>Install scripts verify package integrity against `SHA256SUMS` over HTTPS. Desktop self-updates additionally verify an Ed25519 signature embedded in the binary before installing ([`docs/updates.md`](docs/updates.md)).</sub>

---

## Quick Start (CLI)

```sh
# 1. Connect at least one GPU provider (stored in an encrypted local vault)
icepick connect lium          # or: vast / runpod

# 2. (Optional) Set daily/monthly spending caps before renting
icepick config --daily-budget 5.00 --monthly-budget 50.00

# 3. Inspect live GPU offers ranked by estimated $/1M tokens
icepick offers

# 4. Rent a GPU, verify weights, and open the local SSH tunnel
icepick up
# Or pick a specific model and GPU:
# icepick up --model muse-q4 --gpu 3090

# 5. Call the local OpenAI-compatible API
curl -s http://127.0.0.1:8933/v1/models \
  -H "Authorization: Bearer $(icepick key --show)"

# 6. Check spend and stop when done
icepick stats
icepick down
```

> **Billing note:** Starting a GPU bills your provider account until the GPU is released. Spending limits are off by default and enforced while Icepick is running on an awake computer; Vast.ai has no provider-side deadline, Lium pods cannot self-delete from inside the pod, and GPU VPN traffic fees sit outside spending caps. See [`docs/limits.md#money`](docs/limits.md#money).

Icepick also includes one-click **Open in OpenCode** integration and a built-in MCP server (`icepick mcp`).

---

## Optional GPU VPN

> **Optional — off by default.** You do not need GPU VPN to run models; Icepick's LLM API always runs over its own encrypted SSH tunnel regardless of this setting.

When enabled, Icepick exposes a **local SOCKS5 TCP exit proxy** on `127.0.0.1:10808` (configurable via `--vpn-port`) tunneled over SSH through your active rented GPU, letting selected apps route outbound web requests through the GPU's region and public IP.

### Enabling it

- **Desktop app:** Toggle **GPU VPN** in **Connect** or **Settings** (applies on the next GPU start; fixed while a GPU is running).
- **CLI:**

```sh
# Enable or disable for a single session (leaves saved setting unchanged)
icepick up --vpn
icepick up --no-vpn

# Save as your default and optionally change the local port
icepick config --vpn on --vpn-port 10808

# Route a command through the active GPU exit proxy
curl --proxy socks5h://127.0.0.1:10808 https://ifconfig.me
```

### How it behaves &amp; caveats

- **Per-app TCP proxy, not a system-wide VPN:** Only apps explicitly configured to use `socks5h://127.0.0.1:10808` go through the GPU. UDP is not forwarded.
- **Local-only bind &amp; public destinations only:** Listens on `127.0.0.1` with no authentication; the pod blocks loopback, private LAN ranges, and cloud metadata endpoints.
- **Host visibility:** Hides your IP from destination websites, not from the rented GPU host operator (use HTTPS/TLS end-to-end). Icepick's pod agent writes no traffic logs.
- **Bandwidth fees &amp; idle timer:** Provider egress/bandwidth charges sit **outside** Icepick spending caps. The proxy stops when the GPU stops, and VPN traffic alone does **not** reset the LLM idle auto-stop timer. See [`docs/limits.md#gpu-vpn`](docs/limits.md#gpu-vpn).

---

## Privacy & Security Model

- **Provider keys stay local:** RunPod, Vast.ai, and Lium.io account keys live in a local ChaCha20-Poly1305 encrypted vault (`keys.vault` + adjacent `vault.key`, mode `0600` on Unix / user-only ACL on Windows) and are never sent to the pod ([`docs/limits.md#your-keys`](docs/limits.md#your-keys)).
- **SSH-only tunnel & honest host threat model:** Rented pods expose only SSH (`2222`) with an ephemeral per-session key pair and `PasswordAuthentication no`. `llama-server` binds strictly to loopback inside the pod and forwards to `127.0.0.1:8933`. The pod receives the per-session Icepick API key, and the GPU host operator can inspect memory, prompts, and responses while inference runs ([`docs/limits.md#who-can-read-what`](docs/limits.md#who-can-read-what)).
- **Pinned hashes & signed updates:** Every pod layer on [`the1905/icepick-core`](https://huggingface.co/the1905/icepick-core) and every model GGUF shard is SHA-256 verified before startup. Desktop auto-updates require a valid Ed25519 signature and exact SHA-256 match ([`docs/updates.md`](docs/updates.md)).
- **Optional GPU VPN:** Off by default; see [Optional GPU VPN](#optional-gpu-vpn) for the opt-in local SOCKS5 proxy (`127.0.0.1:10808`), host visibility, and bandwidth fee notes.

---

## Monorepo Layout & Building From Source

| Directory | Contents |
|---|---|
| `crates/` | Native GPUI desktop app (`icepick-app`) and CLI (`icepick-cli`) across 14 Rust crates |
| `engine/crates/` | GPU pod supervisor (`icepick-agent`) and wire protocol/catalog (`icepick-proto`) |
| `engine/llama.cpp/` | Custom `llama.cpp` fork with Blackwell (`sm_120`) and Ampere/Ada (`sm_86`/`sm_89`) CUDA and server patches |
| `engine/docker/pod/` | Ubuntu 24.04 + CUDA + SSH + `icepick-agent` container recipe |
| `packaging/` | Cross-platform bundlers (macOS `.dmg`/`.zip`, Linux `.tar.gz`, Windows `.zip`), installers, and Homebrew renderer |
| `site/` | Zero-dependency static landing page and automated test suite |

Preview the desktop app offline with deterministic sample data (no provider keys or GPU spend):

```sh
cargo run -p icepick-app --features demo -- --demo
```

Run the test suites (see [`CONTRIBUTING.md`](CONTRIBUTING.md) for Linux system library prerequisites):

```sh
# Desktop app & CLI
cargo test --locked --workspace

# GPU pod runtime
(cd engine && cargo test --locked --workspace)

# Packaging & static site
python3 -m unittest discover -s packaging/homebrew -p 'test_*.py'
python3 -m unittest discover -s site/tests -p '*_test.py'
```

Rebuild the GPU pod container locally with Docker:

```sh
engine/scripts/build-pod.sh sm120 icepick-pod:sm120          # Blackwell (RTX 5090 / PRO 4000 / PRO 4500)
engine/scripts/build-pod.sh ampere-ada icepick-pod:ampere-ada # Ampere & Ada (RTX 3090 / RTX 4090)
```

For crate-level architecture details, see [`docs/architecture.md`](docs/architecture.md).

---

## License & Third-Party Notices

- **Icepick source code** (desktop app, CLI, pod agent, packaging, site, and `IcepickDisplay.ttf`): **[MIT License](LICENSE)**.
- **Embedded `engine/llama.cpp` fork:** MIT License ([`engine/llama.cpp/LICENSE`](engine/llama.cpp/LICENSE)), with third-party notices in `engine/llama.cpp/licenses/`.
- **Default model weights (downloaded at GPU start, not bundled):**
  - **Qwen4-35B-A3B Uncensored Heretic v3** by [OS-Software](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) (Apache-2.0)
  - **Muse-Glimmer-1.5-30B-Unbound** by [nokeep](https://nokeep.ai) ([INT4](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF) / [NVFP4](https://huggingface.co/the1905/Muse-Glimmer-1.5-30B-Unbound-NVFP4-GGUF), Apache-2.0)
- **Bundled UI & web fonts:** Inter, JetBrains Mono, Big Shoulders Display, and Hanken Grotesk under **SIL OFL 1.1** (see [`crates/ui/assets/fonts/README.md`](crates/ui/assets/fonts/README.md) and [`site/fonts/LICENSES.md`](site/fonts/LICENSES.md)).

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).
