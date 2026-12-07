# Security Policy

## Reporting a Vulnerability

Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.

Instead, please use GitHub's **Private vulnerability reporting** feature for this repository:

1. Go to the **Security** tab of this repository.
2. Select **Report a vulnerability**.
3. Describe the vulnerability, including:
   - A description of the issue and its potential impact
   - Steps to reproduce, if applicable
   - The affected version, commit, or component
   - Any suggested fix or mitigation, if known

You can also start a report directly at `https://github.com/WANAB3/photon-r9700/security/advisories/new`.

## What to Expect

- We will acknowledge receipt of your report as soon as reasonably possible.
- We will investigate the report and coordinate disclosure before making details public.
- Please do not publicly disclose a vulnerability until a fix has been released and coordinated.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| Latest `main` | Yes |
| Older releases | Best effort |

## Scope

This policy covers the code in this repository, including `photon_r9700/`, `scripts/`, `configs/`, and `benchmarks/`. Upstream inference engines, PyTorch, ROCm, and model weights are governed by their respective upstream security policies.
