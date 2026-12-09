# WarpBit Commercial Dual-Licensing

**WarpBit** is dual-licensed:

1. **Open-Source License (GNU AGPL v3.0)**
   - Free for personal use, academic research, benchmarking, and open-source projects that comply with the terms of the [GNU Affero General Public License v3.0](LICENSE) (including releasing modifications and full network-service source code under AGPL-3.0).

2. **Commercial License (Proprietary / Enterprise)**
   - Required if you wish to:
     - Integrate WarpBit CUDA kernels (`H4-G128`, `T2.5`, `zc_embed`) or the vLLM plugin into **closed-source / proprietary products, appliances, or commercial cloud/API services** without open-sourcing your application under AGPL-3.0;
     - License **WarpBit Vault** (full-VRAM ciphertext storage + transient ~2 ns GPU SM register decryption DRM, `max_err = 0.0`, closed-source binary SDK);
     - Commission custom model quantization (`7B–72B+`, MoE, multimodal, speech) and production GPU kernel tuning (`RTX 4090 / L20 / L40S / A100 / H100`).

> **Note on Pre-Quantized Model Weights:** Pre-quantized checkpoints hosted on HuggingFace and ModelScope remain governed by their respective upstream base-model licenses (e.g., Apache-2.0 for Qwen3.5 weights). This dual-license governs the **WarpBit** CUDA kernels, quantizers, CLI, and vLLM inference engine code.

To request a commercial license quote, custom model/GPU optimization, or a 7-day black-box **WarpBit Vault** PoC evaluation, contact **Lishu Technologies**:

- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)
- **WeChat**: `MG31t96`
