<div align="center">

# WarpBit

**Run Large Models Efficiently on Consumer GPUs**

Model compression and native GPU runtime designed to significantly reduce VRAM usage while preserving output quality across text, video, image, and audio models.

[English](README.md) · [简体中文](README_ZH.md)

[Quick Start](#quick-start--self-verification) · [Available Models](#available-models) · [Supported GPUs](#supported-consumer-gpus) · [Custom Adaptation](docs/SERVICES.md)

</div>

---

## Overview

Running modern large language models and multimodal diffusion models locally is often constrained by GPU memory capacity and memory bandwidth rather than compute alone.

WarpBit provides compact single-file GGUF model releases paired with a lightweight Apache-2.0 inference adapter and prebuilt native GPU runtimes, enabling large text, MoE, video, image, and audio models to run smoothly across consumer **NVIDIA (RTX 20 / 30 / 40 / 50 series)** and **AMD (RX 7000 / 9000 series)** GPUs.

---

## Available Models

All model-level speed and memory figures below were measured directly on an **NVIDIA L4 (24 GB, Ada Lovelace consumer architecture)** with zero silent slow-path fallbacks (`fallback_launches == 0`). See [`model_cards/`](model_cards/) for detailed per-model specifications.

| Model | Runtime Requirements | Measured Performance (L4) | Quality Reference | Download |
| :--- | :--- | :--- | :--- | :--- |
| **[Qwen4-35B-A3B](model_cards/Qwen4-35B-A3B-3.25b.md)** (`3.25b`)<br>*Text + Vision / MoE* | File: `25.20 GiB` + `480 MiB` `mmproj`<br>Peak VRAM: `15.74 GiB` + `~10.1 GiB` host RAM | Decode (`M=1`, CUDA Graph): **`27.07 tok/s`**<br>Prefill (`2048`): **`1,493.3 tok/s`** | GSM8K `92.5%` · HumanEval `84.15%`<br>ARC-C `59.98%` · GPQA-D `41.41%`<br>MMLU-Pro `46.90%` · WT2 PPL `7.70` | [HuggingFace](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-3.25b-GGUF)<br>[ModelScope](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-HT-3.25b-GGUF) |
| **[Qwen3.8-27B](model_cards/Qwen3.8-27B-2.5b.md)** (`2.5b`)<br>*Text + Vision / Dense* | File: `12.70 GiB` + `308 MiB` `mmproj`<br>Peak VRAM: `13.28 GiB` (fits 16 GB GPUs) | Decode (`M=1`, CUDA Graph): **`14.76 tok/s`** (`68.3%` E2E bandwidth)<br>Prefill (`2048`): **`669.4 tok/s`** | WikiText-2 PPL `7.86` (full)<br>`6.39` (8×2048) · VLM `4/4` exact match | [HuggingFace](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF)<br>[ModelScope](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) |
| **[Wan2.2-I2V-A14B](model_cards/Wan2.2-I2V-A14B-4b.md)** (`4b`)<br>*Video / Dual-Expert DiT* | Files: `7.40 + 6.01 = 13.41 GiB`<br>Dual 14B + Dual LoRA resident: `14.87 GiB`<br>480P×49f peak: `18.96 GiB` (single-expert: `12.37 GiB`) | 480P×49f (8 steps, dual-resident): **`26.7s / 27.1s`** per step<br>480P×81f (single): `48.95s/step`<br>720P×49f (single): `78.89s/step` | Reload diff `0.0`; ComfyUI 1-click workflow + zero-merge 8-step LoRA | [HuggingFace](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) |
| **[Z-Image-Turbo](model_cards/Z-Image-Turbo-6.5b.md)** (`6.5b`)<br>*Image / DiT* | File: `4.80 GiB`<br>DiT VRAM: `4.84 GiB` (`-57.8%` vs BF16)<br>Full pipe peak: `13.04 GiB` (vs `19.77 GiB` BF16) | 1024×1024 (9 steps): **`14.65s`** (`96.0%` of BF16)<br>2048×1024 (9 steps): **`30.40s`** (`98.9%` of BF16) | Same-seed latent cosine vs BF16: **`0.971`**<br>Reload diff `0.0` | [HuggingFace](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF) |
| **[ACE-Step 1.5 XL Turbo](model_cards/ACE-Step-1.5-XL-Turbo-7.35b.md)** (`7.35b`)<br>*Audio / DiT* | File: `3.67 GiB`<br>Peak VRAM: `3.70 GiB` (`-52.6%` vs BF16) | 20s stereo (8 steps): **`111.9 ms/step`** (`0.90s` total, `78.4%` of BF16) | Same-seed latent cosine vs BF16: **`0.978`**<br>Reload diff `0.0` | [HuggingFace](https://huggingface.co/Jugan1996/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) |

> **Note on evaluation scope**: For `Qwen4-35B-A3B`, `ARC-Challenge` (1,172), `GPQA-Diamond` (198), and `HumanEval` (164) are full-set runs; `GSM8K` (200) and `MMLU-Pro` (420) are fixed-subset runs executed via `lm-evaluation-harness`.

---

## Supported Consumer GPUs

Prebuilt native runtime libraries (`libwarpbit_consumer_<arch>.so`, distributed via GitHub Releases) have been compiled and verified on real silicon across **6 consumer GPU generations** (`wb_op_selftest() == 0`). Full per-tier measurements are documented in [docs/HARDWARE_SUPPORT.md](docs/HARDWARE_SUPPORT.md).

| GPU Family / Verified Silicon | Arch | Runtime / Precision | Measured STREAM | H4–H8 Dequant (% STREAM) | T20 / T3B2 Dequant | Release Binary |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA RTX 20 Series** (`RTX 2080 Ti`) | `sm_75` | CUDA 12.8 · Native FP16 | `543.4 GB/s` | **478–491 GB/s** (`88.0%–92.5%`) | `419` / `339 GB/s` | `libwarpbit_consumer_sm_75.so` |
| **NVIDIA RTX 30 Series** (`RTX 3060`) | `sm_86` | CUDA 12.8 · FP16 + BF16 | `333.7 GB/s` | **327–329 GB/s** (`97.9%–98.6%`) | `300` / `235 GB/s` | `libwarpbit_consumer_sm_86.so` |
| **NVIDIA RTX 40 Series / L4** (`RTX 4090`) | `sm_89` | CUDA 12.8 · FP16 + BF16 | `913.4 GB/s` | **852–860 GB/s** (`91.3%–94.2%`) | `859` / `850 GB/s` | `libwarpbit_consumer_sm_89.so` |
| **NVIDIA RTX 50 Series** (`RTX 5090`) | `sm_120` | CUDA 12.8 · FP16 + BF16 | `~1,460 GB/s` | **1,378–1,425 GB/s** (`93.1%–108.8%`) | `1,151` / `1,141 GB/s` | `libwarpbit_consumer_sm_120.so` |
| **AMD Radeon RX 7000** (`RX 7900 XTX`) | `gfx1100` | ROCm 7.2 · FP16 + BF16 | `~834 GB/s` | **606–649 GB/s** (`72.5%–77.7%`) | `295` / `489 GB/s` | `libwarpbit_consumer_gfx1100.so` |
| **AMD Radeon RX 9000** (`RX 9070 XT`) | `gfx1201` | ROCm 7.2 · FP16 + BF16 | `616.4 GB/s` | **531–549 GB/s** (`86.2%–89.5%`) | `293` / `357 GB/s` | `libwarpbit_consumer_gfx1201.so` |

---

## Quick Start & Self-Verification

### 1. ComfyUI 1-Click Deployment (Windows & Linux · NVIDIA & AMD)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lishu-Technologies/WarpBit.git ComfyUI-WarpBit
```

Restart ComfyUI, place any WarpBit `.gguf` diffusion checkpoint in `ComfyUI/models/unet/`, and use **`WarpBit GGUF Diffusion Loader`** (`WarpBitLoaderGGUF`) + **`WarpBit Zero-Merge Runtime LoRA`** (`WarpBitRuntimeLoRALoader`). On first launch, the node automatically detects your GPU (NVIDIA RTX 20/30/40/50 or AMD RX 7000/9000) and downloads the SHA-256 verified native binary (`warpbit_consumer_cuda_win64.dll` / `warpbit_consumer_hip_win64.dll` on Windows, or `libwarpbit_consumer_<arch>.so` on Linux/WSL2) from [GitHub Releases](https://github.com/Lishu-Technologies/WarpBit/releases) into `~/.cache/warpbit/lib/`.

### 2. Python Runtime & Self-Verification

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install -e .
```

Supported environments: **Windows x64** (`warpbit_consumer_cuda_win64.dll` for CUDA 12.x / `warpbit_consumer_hip_win64.dll` for AMD HIP 6.4+) and **Linux / WSL2** (`libwarpbit_consumer_<arch>.so` for CUDA 12.x or ROCm 7.2+), Python 3.10+.

```python
from warpbit_runtime import ConsumerRuntime

# Auto-detects GPU architecture and loads (or auto-downloads) the matching native runtime
with ConsumerRuntime() as rt:
    info = rt.device_info()
    print(f"Active GPU: {info.device_name} ({info.arch_name}, bf16={info.has_bf16})")
    rt.selftest()
```

For `PyTorch`, `Diffusers`, `ComfyUI`, and `GGUF` metadata inspection, see [`comfyui_warpbit/nodes.py`](comfyui_warpbit/nodes.py), [`python/warpbit_runtime/gguf_loader.py`](python/warpbit_runtime/gguf_loader.py), and [`csrc/include/warpbit_abi.h`](csrc/include/warpbit_abi.h).

### 3. Self-Verification

Run the verification script directly on your own GPU to confirm native kernel parity, effective bandwidth relative to STREAM, telemetry counters, and GGUF header metadata:

```bash
warpbit-verify --check-bandwidth --json report.json
# Optional: specify a local binary or inspect a WarpBit GGUF checkpoint
warpbit-verify --model /path/to/model.gguf --lib /path/to/runtime_binary
```

The verification script reports:
- Active GPU properties (`arch_name`, SM/CU count, L2 cache size, total VRAM, native FP16/BF16 capability);
- Built-in parity self-test status (`wb_op_selftest() == 0`) and telemetry (`fallback_launches == 0`, `hot_path_mallocs == 0`);
- Measured effective bandwidth relative to your device's measured STREAM bandwidth.

---

## Key Characteristics

- **Focus on Output Quality Preservation**: Compression configurations are tuned to keep reasoning, coding, and visual/audio fidelity intact rather than trading quality away for nominal bit-width numbers.
- **Built for Real Runtime Efficiency**: Native GPU kernels are engineered to approach hardware memory bandwidth limits across NVIDIA and AMD consumer GPUs, with CUDA/HIP Graph compatibility and zero hot-path allocations.
- **Friendly to Private Environments**: Models run locally as self-contained files with no external telemetry or cloud dependencies, respecting your weights and data privacy.

---

## Need Adaptation for Your Own Models?

In addition to the publicly available models above, we provide compression and runtime adaptation support for private models (including domain-specific small models, multimodal pipelines, and large-scale deployments) tailored to your target hardware and evaluation metrics.

If you would like to discuss feasibility or request an evaluation for your use case, please see [Custom Model Adaptation & Services](docs/SERVICES.md).

---

## Open-Source Scope & Licensing

| Component | License / Terms | Notes |
| :--- | :--- | :--- |
| Inference adapters, C-ABI header (`warpbit_abi.h`), and verification scripts (this repository) | **Apache-2.0** | Free to use, modify, and integrate (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). |
| Prebuilt native runtime binaries (`libwarpbit_consumer_<arch>.so`) | **Free Binary License** | Free for running publicly released WarpBit models via GitHub Releases; closed-source binaries, reverse engineering or commercial repackaging prohibited. |
| Compression toolchain & private model adaptation | **Commercial / Proprietary** | Not open-sourced; available via custom adaptation and commercial licensing. |

For details on model-specific weights, please follow both the original upstream model license and the license listed on each model repository page.
