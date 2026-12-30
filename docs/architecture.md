# Architecture

Icepick is a single self-contained monorepo covering the native desktop app, CLI, GPU pod runtime, custom `llama.cpp` inference engine, cross-platform packaging, and static landing site.

```text
icepick/
├── crates/               # Desktop app (Rust + GPUI) and CLI (`icepick`)
│   ├── app/              # Desktop binary entry point & macOS/Linux/Windows shell
│   ├── cli/              # Terminal CLI (`up`, `down`, `status`, `serve`, `mcp`, `stats`, `offers`, `connect`, `key`, `config`)
│   ├── ui/               # Native GPUI views, particle canvas, floating pickers, screenshot tests
│   ├── view/             # Pure platform-independent view models & formatting logic
│   ├── engine/           # Session state machine, spending caps, idle auto-stop, safety coordinator
│   ├── control/          # Local IPC socket & single-instance command bridge between GUI and CLI
│   ├── link/             # Pod bootstrapper, SSH tunnel, local API proxy, Hugging Face image resolver
│   ├── providers/        # RunPod, Vast.ai, and Lium.io API clients & offer ranker
│   ├── store/            # Local ChaCha20-Poly1305 encrypted vault, settings, usage ledger, OpenCode integration
│   ├── update/           # Ed25519-signed GitHub Releases self-updater with atomic rollback
│   ├── model/            # Shared domain types, editions, model catalog, hardware specs
│   ├── owner/            # Cross-process ownership lock coordination
│   ├── system/           # OS abstractions (legacy keychain migration, sleep/wake, browser links, processes)
│   └── fakes/            # Deterministic offline fakes for UI tests and `--demo` mode
├── engine/               # Everything that runs on the rented NVIDIA GPU pod
│   ├── crates/
│   │   ├── icepick-agent/  # Static musl supervisor: verifies model weights, runs llama-server, enforces dead-man idle/TTL stop
│   │   └── icepick-proto/  # Wire protocol & pinned SHA-256 model catalog
│   ├── docker/pod/       # Minimal Ubuntu 24.04 + CUDA + SSH + icepick-agent container
│   ├── scripts/          # Reproducible pod & llama.cpp Docker build script
│   └── llama.cpp/        # Custom llama.cpp fork (Blackwell sm_120 & Ampere/Ada sm_86/sm_89 CUDA + server patches)
├── packaging/            # macOS (.dmg/.zip), Linux (.tar.gz), Windows (.zip), installers, Homebrew renderer
└── site/                 # Zero-dependency static landing page & verification test suite
```

## Security & privacy model

1. **Provider keys stay local:** RunPod, Vast.ai, and Lium.io account keys are stored locally in a ChaCha20-Poly1305 encrypted file (`keys.vault`) with its 32-byte key alongside it in `vault.key` (mode `0600` on Unix / user-only ACL on Windows) and are never sent to the pod. See [docs/limits.md#your-keys](limits.md#your-keys).
2. **SSH-only pod access:** Rented pods expose only port `2222` (SSH) with an ephemeral per-session key pair and `PasswordAuthentication no`. `llama-server` binds strictly to loopback inside the pod and is tunneled to `127.0.0.1:8933` on your workstation. The pod receives the per-session Icepick local API key, and the GPU host operator can inspect memory and prompts/responses while inference runs ([docs/limits.md#who-can-read-what](limits.md#who-can-read-what)).
3. **Content-addressed runtime & weights:** Every pod image layer (from [`the1905/icepick-core`](https://huggingface.co/the1905/icepick-core) on Hugging Face) and every GGUF model shard is SHA-256 verified against pinned digests before serving requests.
4. **Optional GPU VPN:** When enabled before starting a GPU, Icepick opens a local SOCKS5 proxy (`127.0.0.1:10808`) exiting through the rented GPU over the SSH tunnel. Provider bandwidth charges are outside Icepick's spending limits.
5. **Spending limits & auto-stop:** Optional daily and monthly spending caps and idle auto-stop run while Icepick is open on an awake machine, complemented by pod-side hard-TTL shutdown where supported ([docs/limits.md#money](limits.md#money)).

## Engine optimizations (`engine/llama.cpp`)

Icepick's custom `llama.cpp` fork adds targeted CUDA and server optimizations for Blackwell (`sm_120`), Ada (`sm_89`), and Ampere (`sm_86`) GPUs:

- **Fused CUDA kernels & speculative decoding:** Custom fused matvec/attention paths plus speculative draft/MTP decoding tuned for Qwen4-35B-A3B (`UD-Q4_K_XL` / `UD-Q3_K_XL`) and Muse-Glimmer-1.5-30B (`NVFP4T` / `INT4-Q4_K`).
- **Low-latency follow-ups:** Single-pass chat template rendering, prompt token reuse (`word-memory`), GPU-resident draft/checkpoint state, and elimination of multi-second pinned-memory stalls during prompt save on 24 GB hosts.
- **Vision support:** Host-memory vision projector offload option (`ICEPICK_ON=pictures-host`) so multimodal image inputs work reliably across 24 GB and 32 GB GPUs.
