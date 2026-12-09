<div align="center">

# ⚡ WarpBit

**Ultra-Low-Bit Register-Level CUDA Kernels & Drop-in vLLM Inference Engine**

*Run **Qwen3.5-27B at 24.5 tok/s** on a single **12 GB RTX 3060** (beating unquantized BF16 9B) — or run **4.125-bit Qwen3.5-9B 55.5% faster than vLLM AWQ-Marlin** with **4.2× KV Cache capacity**.*

[![License](https://img.shields.io/badge/License-AGPL_3.0_%2F_Commercial-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.x_%2F_13.x-76B900.svg)](#installation)
[![vLLM](https://img.shields.io/badge/vLLM-0.34%2B-orange.svg)](#quick-start)

[**H4 Architecture**](docs/ARCHITECTURE_H4.md) | [**T2.5 Architecture**](docs/ARCHITECTURE_T25.md) | [**Benchmark Methodology**](docs/BENCHMARK_METHODOLOGY.md) | [**Pre-Quantized Models (HF)**](#pre-quantized-checkpoints) | [**Commercial Licensing**](COMMERCIAL_LICENSE.md)

<br>

<img src="docs/assets/warpbit_benchmark_en.png" alt="WarpBit Verified RTX 3060 12 GB Benchmark Overview" width="100%" />

</div>

---

## Why WarpBit?

Standard 4-bit inference stacks (AWQ, GPTQ, BitsAndBytes) leave `embed_tokens`, `lm_head`, and hybrid linear-attention projections in FP16/BF16 — wasting **3+ GiB of VRAM** on 9B–27B models, starving KV Cache concurrency, and hitting Shared Memory bank-conflict walls on consumer and edge GPUs.

**WarpBit** eliminates both bottlenecks at the hardware register level:

1. **WarpBit-H4 (`4.125 bits/weight`) — High-Throughput All-Layer Compression**
   - Compresses **100% of linear projections + `embed_tokens` + `lm_head`** into `4.125 bits/weight`.
   - **Zero-Shared-Memory Warp-Shuffle FWHT-128** (`3.40 µs` at `B=8, K=4096`) disperses weight outliers online.
   - **Zero-LUT Register `lop3.b32` + `add.rn.f16x2` + Tensor Core `mma.f16`** achieves **`314.3 GB/s`** (`87.3%` of RTX 3060's `360 GB/s` spec bandwidth).
   - Hadamard-domain Hessian GPTQ cuts NLL degradation by **83%–88%** over naive 4-bit with zero runtime overhead.

2. **WarpBit-T2.5 (`2.5-bit` Bitshift Trellis) — 27B Class Models on a Single 12 GB GPU**
   - **256-state (`L=13`) Irwin-Hall Bitshift Trellis** (`2.625 bits/weight` incl. FP16 G128 scale) with exact GPU Viterbi DP + Block-LDLQ error feedback and 1-cycle `__shfl_up_sync` cross-lane state passing.
   - **Dual-Pipeline Heterogeneous `B=1` CUDA Kernel** simultaneously saturates Ampere **LSU Shared-Memory LUT (62.5%)** and **INT32 ALU Register Decode (37.5%)**, hitting **`243–258 GB/s`** (`~80%` of raw DRAM read ceiling).
   - **Zero-Copy Mapped Pinned-Host `embed_tokens`** (`0.00 GiB` GPU VRAM, `100%` FULL CUDA Graph safe).

---

## Verified Benchmarks (Single RTX 3060 12 GB, vLLM 0.34.0)

*All vLLM runs measured on identical hardware (NVIDIA RTX 3060 12 GB, `sm_86`, WSL2 Ubuntu-24.04), identical engine (`vLLM 0.34.0 + PyTorch 2.14.0+cu130 + FULL CUDA Graph`), and zero prefix caching.*

### 1. WarpBit-H4 vs. Official vLLM AWQ-Marlin (`Qwen3.5-9B`)

| Metric / Workload | **WarpBit-H4 (4.125-bit)** | **vLLM AWQ-Marlin (Official)** | **GGUF Q4_K_M** | **WarpBit Advantage** |
| :--- | :---: | :---: | :---: | :---: |
| **GPU Weight Footprint** | **`4.59 GiB`** *(4.62 GB disk)* | `7.53 GiB` | `5.78 GB` | **-2.94 GiB (-39.0%)** |
| **4K Context KV Capacity** | **`75,589 tok` (`18.45×`)** | `18,711 tok` (`4.36×`) | — | **4.2× concurrency** |
| **16K Context KV Capacity** | **`91,168 tok` (`5.50×`)** | **OOM** *(max 11,520)* | — | **OOM → 5.50× stable** |
| **1K / B=1 Throughput** | **`71.19 tok/s`** *(14.4 ms)* | `45.78 tok/s` *(22.1 ms)* | — | **+55.5% faster** |
| **1K / B=2 Throughput** | **`120.91 tok/s`** *(15.9 ms)* | `83.56 tok/s` *(23.2 ms)* | — | **+44.7% faster** |
| **1K / B=4 Throughput** | **`241.30 tok/s`** *(17.5 ms)* | `168.62 tok/s` *(23.8 ms)* | — | **+43.1% faster** |
| **1K / B=8 Throughput** | **`416.88 tok/s`** *(peak 461.3)* | `342.34 tok/s` *(27.0 ms)* | — | **+21.8% faster** |
| **Fiction Top-1 Accuracy** | **`44.43%`** | — | `44.12%` | **Higher quality, 1.16 GB smaller** |

### 2. WarpBit-T2.5: Running `Qwen3.5-27B` on a Single 12 GB GPU

Evaluated on a frozen 8,192-token mixed technical & fiction benchmark panel:

| Model & Format | GPU Weights | Fits Single 12 GB GPU? | Decode Speed (`B=1`) | Tech NLL (↓) | Tech Top-1 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-27B` Unquantized BF16 | `50.1 GiB` | No *(needs 80 GB)* | — | `1.3775` | `67.48%` |
| **`Qwen3.5-27B` WarpBit-T2.5** | **`8.28 GiB`** | **Yes (+2.48 GiB free KV!)** | **`24.5 tok/s`** | **`1.4987`** | **`65.11%`** |
| `Qwen3.5-9B` Unquantized BF16 | `19.31 GB` | No | — | `1.5563` | `64.58%` |
| `Qwen3.5-9B` GGUF Q4_K_M | `5.78 GB` | Yes | — | `1.5740` | `64.36%` |

> **Key Takeaway:** A **27B model compressed with WarpBit-T2.5** fits comfortably inside a single 12 GB RTX 3060 at **24.5 tok/s** and **outperforms an unquantized 19.3 GB BF16 9B model** on both perplexity and Top-1 accuracy.

---

## Installation

Requirements: Linux / WSL2, NVIDIA GPU (`sm_80` / `sm_86` / `sm_89` / `sm_90`), CUDA Toolkit (`nvcc`), PyTorch ≥ 2.3, vLLM ≥ 0.30.

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit

# 1. Install package
pip install --no-build-isolation -e .

# 2. Compile CUDA kernels (auto-detects your GPU sm_XX architecture)
warpbit build

# 3. Verify GPU, vLLM, and compiled shared libraries
warpbit doctor
```

---

## Pre-Quantized Checkpoints

Ready-to-run self-contained checkpoints on HuggingFace (no local quantization step required):

| Checkpoint | Format | GPU Weights | Target Hardware | HuggingFace Repo |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3.5-9B-WarpBit-H4`** | `4.125-bit` H4-G128-GPTQ | `4.59 GiB` | 8 GB–16 GB+ GPUs (high concurrency) | [`Jugan1996/Qwen3.5-9B-WarpBit-H4`](https://huggingface.co/Jugan1996/Qwen3.5-9B-WarpBit-H4) |
| **`Qwen3.5-27B-WarpBit-T2.5`** | `2.5-bit` Bitshift Trellis + Zero-Copy Embed | `8.28 GiB` | Single 12 GB+ GPUs (`24.5 tok/s`) | [`Jugan1996/Qwen3.5-27B-WarpBit-T2.5`](https://huggingface.co/Jugan1996/Qwen3.5-27B-WarpBit-T2.5) |

---

## Quick Start

WarpBit's unified vLLM plugin automatically detects whether a checkpoint directory is **WarpBit-H4** or **WarpBit-T2.5** (and transparently passes standard AWQ/GPTQ/BF16 models straight through to vLLM).

### 1. Launch an OpenAI-Compatible API Server

```bash
# Serve WarpBit-H4 (4.125-bit, high concurrency)
warpbit serve /path/to/Qwen3.5-9B-H4-G128-GPTQ \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 \
  --language-model-only

# Serve WarpBit-T2.5 (27B inside 12 GB VRAM)
warpbit serve /path/to/Qwen3.5-27B-T2p5-LDLQ \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.95 \
  --language-model-only
```

### 2. Run a 10-Second Smoke Test

```bash
warpbit smoke /path/to/Qwen3.5-9B-H4-G128-GPTQ
warpbit smoke /path/to/Qwen3.5-27B-T2p5-LDLQ
```

### 3. Quantize Your Own Model

```bash
# Fast zero-calibration H4-G128 RTN quantization
python quant/quantize_h4_rtn.py --help

# High-accuracy Hadamard-domain Hessian GPTQ quantization
python quant/quantize_h4_gptq.py --help

# Extreme 2.5-bit 256-state Viterbi + Block-LDLQ quantization
python quant/quantize_t25_ldlq.py --help
```

---

## Architecture Generality

All CUDA operators target generic 2D linear projections $Y = X W^\top$ (`Rows % 16 == 0, K % 128 == 0`) and quantized vocabulary lookups — compatible with **Transformer (Llama / Qwen / Mistral / DeepSeek), Hybrid Linear-Attention / Mamba / Gated DeltaNet, MoE, DiT, and Whisper** architectures.

---

## Enterprise & Commercial Solutions — WarpBit Vault

Need **on-premise IP protection for proprietary fine-tuned weights** or **custom multi-GPU kernel tuning**?

- **🔒 WarpBit Vault (Closed-Source Commercial SDK):** Keeps model weights and FP16 scales **100% encrypted in disk & GPU VRAM** (`8.0000 b/B` Shannon entropy, `49.33%` 1-bit key avalanche) and decrypts transiently inside **GPU SM registers for ~2 ns** directly into Tensor Core `mma.f16` — **zero plaintext ever written back to VRAM, `max_err = 0.0` bitwise exact**, and **still faster + 39% smaller than plaintext official vLLM AWQ-Marlin**.
- **⚙️ Custom Model Compression & GPU Optimization:** Turnkey `H4` / `T2.5` quantization, accuracy calibration, and custom CUDA kernel tuning for **RTX 4090 (`sm_89`), L20, L40S, A100, and H100 (`sm_90`)** production deployments.

For commercial licensing (AGPL-free), **WarpBit Vault** 7-day black-box PoC trial keys, or custom model/GPU optimization inquiries:
- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)
- **WeChat**: `MG31t96`

---

## License

**WarpBit** is dual-licensed under the [**GNU Affero General Public License v3.0 (AGPL-3.0)**](LICENSE) and a [**Commercial License**](COMMERCIAL_LICENSE.md):

- **Personal, academic, and open-source use:** Free under [AGPL-3.0](LICENSE).
- **Closed-source commercial products, appliances, or proprietary API services:** Require a [Commercial License](COMMERCIAL_LICENSE.md) (no AGPL-3.0 copyleft obligations).
- **WarpBit Vault (in-register ciphertext inference DRM):** Closed-source commercial SDK licensed separately.
- **Pre-quantized weights (HuggingFace):** Governed by their respective upstream base-model licenses.
