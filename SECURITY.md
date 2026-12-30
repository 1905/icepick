# Security

## Report a vulnerability
Please report it privately on GitHub: **Security → Advisories → [Report a vulnerability](https://github.com/1905/icepick/security/advisories/new)**.

Do not open a public issue, discussion or pull request for a vulnerability that is not fixed yet.

Tell us:
- the version (`icepick --version`) and the operating system
- the steps to reproduce it, and what an attacker gains
- a log or a proof of concept, if you have one

Remove API keys, tokens and private keys first. If a key of yours has leaked, revoke it at the provider before you write to us.

## In scope
- A leak of a provider API key, the local API key or an SSH private key
- Deleting a GPU that Icepick did not rent, or getting around the stop, so that a GPU keeps costing money without a warning
- Using the local API (`127.0.0.1:8933`) without its key
- Flaws in the SSH tunnel or in the GPU VPN proxy
- Getting an update installed without a valid signature. How updates are checked: [docs/updates.md](docs/updates.md)

## Known limits, out of scope
- Whoever owns a rented GPU machine can read its memory and disk while your GPU runs, also your questions and the answers.
  See [Who can read what](docs/limits.md#who-can-read-what).
- Outages and price changes at RunPod, Vast, Lium, Hugging Face or GitHub
- Everything else that [docs/limits.md](docs/limits.md) already describes. A way to make one of these limits worse is in scope.
