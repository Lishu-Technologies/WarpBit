# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in WarpBit (for example, unsafe checkpoint deserialization, memory corruption in CUDA/HIP kernels, or privilege issues in CLI / server components), please **do not** open a public GitHub issue.

Instead, report it privately to:
- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)

Please include:
1. A clear description of the issue and affected files/versions.
2. Minimal reproduction steps or proof-of-concept.
3. Expected impact and any suggested remediation.

We aim to acknowledge security reports within 72 hours and provide a coordinated fix timeline.

## Scope Note on Open-Source `VaultKey`

The open-source `VaultKey.from_passphrase` implementation in `warpbit/v6/f2_fastreg.py` provides deterministic keyed codebook obfuscation for checkpoint binding and is **not** intended as standalone cryptographic DRM. Hardened enterprise key management and watermarking belong to the commercial WarpBit Vault SDK.
