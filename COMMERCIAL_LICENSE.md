# WarpBit Licensing & Commercial Tiers

**WarpBit** is dual-licensed under [**GNU AGPL-3.0-or-later**](LICENSE) and a **Proprietary Commercial License** from **Lishu Technologies**.

To keep open-source adoption frictionless while making enterprise and silicon-vendor boundaries unmistakable, use the tier matrix below:

---

## 1. Clear Boundary: Community (Free) vs. Commercial License

| Scenario / Use Case | Community Open-Source (`AGPL-3.0`) | Commercial / Enterprise License |
| :--- | :---: | :---: |
| **Personal use, local evaluation & academic research** | Free | Not required |
| **Reproducible benchmarking & open-source projects** (releasing modifications & network-service source under AGPL-3.0) | Free | Not required |
| **NVIDIA CUDA · AMD ROCm/HIP · Hygon HIP reference kernels** (`H4`, `256S`, `1024S`, `libwarpbit_ep.so`, `WarpInf-F2`, CLI/SDK) | Free (under AGPL-3.0) | Available AGPL-free |
| **Closed-source commercial products, appliances, or SaaS** (without AGPL-3.0 source disclosure) | Not permitted | **Required** |
| **Paid / hosted inference API services** (closed-source serving endpoints) | Not permitted | **Required** |
| **6 Domestic AI Accelerator Native Backends & Trillion-Parameter Clusters** (Hygon DCU v4 LDS auto-tuned + 1.526T multi-replica serving, Huawei Ascend 910B2 Ascend C + ACL Graph, MetaX MACA, Iluvatar CoreX, Moore Threads MUSA, Enflame Triton-GCU) | Not included in OSS repo | **Commercial Native Pack** |
| **Private Data-Free Quantizer Factory** (custom `7B–1T+` LLMs, MoEs, Omni, Video/Image DiTs) | Closed-source | **Commercial Service / License** |
| **Hardened WarpBit Vault SDK** (full-VRAM ciphertext + transient SM register decryption DRM binary SDK; distinct from OSS keyed obfuscation `VaultKey`) | Closed-source | **Commercial SDK License** |

---

## 2. Upstream Model Weights Notice

Pre-quantized derivative checkpoints hosted on HuggingFace (`Jugan1996`) and ModelScope (`jugan96`) remain governed by their respective upstream base-model licenses (e.g., Apache-2.0, MIT, Qwen License, Gemma Terms of Use, DeepSeek License). This dual-license governs the **WarpBit** runtime, CUDA/ROCm/HIP/Triton kernels, quantizer factory, CLI, and serving integrations.

---

## 3. Fast-Track 7-Day Technical PoC & Commercial Contact

For **chip vendors, AI data centers (智算中心), enterprise LLM deployments, or investor technical due diligence**, Lishu Technologies provides pre-compiled evaluation packages and 7-day black-box PoCs on your target hardware:

- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)
- **WeChat**: `MG31t96`
- **Portal**: [github.lishudijun.com](https://github.lishudijun.com)
