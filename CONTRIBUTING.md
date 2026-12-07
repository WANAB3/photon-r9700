# Contributing to photon-r9700

Thank you for your interest in contributing to `photon-r9700` (**PHOTON-Ω**)!

## How to Contribute

1. Check existing [Issues](https://github.com/WANAB3/photon-r9700/issues) or open a new issue to discuss larger architectural changes first.
2. Fork the repository and create a branch from `main` (e.g., `fix/short-description` or `feat/short-description`).
3. Make your changes, ensure all routing/chunking logic remains **100% domain-agnostic** (no hardcoded benchmark terms or stopwords), and verify syntax and benchmark regressions.
4. Open a pull request against `main` describing what changed, why, and what measurements were verified.

## Development Setup

`photon-r9700` requires Python 3.11 or later.

```bash
git clone https://github.com/WANAB3/photon-r9700.git
cd photon-r9700
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env.local
```

## Verification Checks

Before opening a pull request, please verify:

```bash
python3 -m py_compile photon_r9700/*.py photon_r9700/pure_transformer/*.py benchmarks/*.py
for f in scripts/*.sh; do bash -n "$f"; done
```

Never commit `.env.local`, API keys, personal home paths, or model weight files.

## Reporting Security Issues

Do not open a public issue for a security vulnerability. See [SECURITY.md](SECURITY.md) for private vulnerability reporting.

## License

By contributing to this repository, you agree that your contributions will be licensed under the same license as the project: **[photon-r9700 (PHOTON-Ω) Noncommercial No-Fee License 1.2](LICENSE)**.
