![WarpBit Hero Banner](assets/hero_banner.png)

<div align="center">

<img src="assets/warpbit_logo.png" alt="WarpBit Logo" width="68" />

# WarpBit

**Run Flagship LLMs, Video, Image & Music Models on Everyday Consumer GPUs**

[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a.svg)](LICENSE)
[![Models](https://img.shields.io/badge/Models-5_Flagships-2563eb.svg)](#available-models)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-1--Click_Nodes-10b981.svg)](#quick-start)
[![Platforms](https://img.shields.io/badge/Platforms-Windows_%7C_Linux-0ea5e9.svg)](https://github.com/Lishu-Technologies/WarpBit/releases)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-RTX_20%E2%80%9350_Series-76b900.svg)](#supported-consumer-gpus)
[![AMD](https://img.shields.io/badge/AMD-RX_7000_%26_9000_Series-ed1c24.svg)](#supported-consumer-gpus)
[![Portal](https://img.shields.io/badge/Official_Portal-lishudijun.com-8A2BE2.svg)](https://lishudijun.com/)

[English](README.md) · [简体中文](README_ZH.md)

[Visual Proof](#see-the-quality-same-seed-bf16-vs-warpbit) · [Available Models](#available-models) · [Quick Start](#quick-start) · [Supported GPUs](#supported-consumer-gpus) · [Custom Adaptation](docs/SERVICES.md) · [Official Portal](https://lishudijun.com/)

</div>

---

## Why WarpBit?

Local AI is almost always limited by **GPU memory capacity and memory bandwidth**, not compute.

WarpBit shrinks flagship text, vision, video, image, and 48 kHz music models by **53%–76%** while keeping output quality virtually indistinguishable from full BF16 — paired with a lightweight **Apache-2.0** runtime adapter and **ComfyUI 1-click nodes** that auto-download prebuilt Windows & Linux binaries for both **NVIDIA** and **AMD** consumer GPUs.

> [!TIP]
> **Zero C++/CUDA compilation required.** Clone this repo into `ComfyUI/custom_nodes/ComfyUI-WarpBit` (or install via `pip install -e .`), and WarpBit automatically detects your GPU and fetches the SHA-256 verified native binary from [GitHub Releases](https://github.com/Lishu-Technologies/WarpBit/releases).

---

## See the Quality: Same-Seed BF16 vs WarpBit

### 1. Video Generation — Wan2.2-I2V-A14B (Dual-14B Resident on a Single 24 GB GPU)

*Left: Official BF16 (20 steps) · Right: WarpBit 4b + 8-Step LoRA (`13.41 GiB` dual-expert pair, same seed, `832×480 × 49f`)*

| Cinematic Portrait (Backlit Hair & Skin) | Cyberpunk Rain (Dark Reflections & Neon) |
| :---: | :---: |
| ![Wan2.2 Portrait BF16 vs WarpBit](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF/resolve/main/assets/hero_1_portrait_bf16_vs_warpbit4b.gif) | ![Wan2.2 Cyberpunk BF16 vs WarpBit](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF/resolve/main/assets/hero_2_cyberpunk_bf16_vs_warpbit4b.gif) |

### 2. Image Generation — Z-Image-Turbo (300% Pixel Crops · Same Seed · 9 Steps)

*Left: Official BF16 (`11.46 GiB` DiT) · Right: WarpBit 6.5b (`4.84 GiB` DiT, `96%–99%` native speed)*

| Bilingual CN/EN Poster Text | Backlit Portrait (Eyes / Hair) | Glass Perfume & Micro-Label |
| :---: | :---: | :---: |
| ![Poster 300% Crop](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_1_bilingual_poster.png) | ![Portrait 300% Crop](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_2_portrait_macro.png) | ![Perfume 300% Crop](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF/resolve/main/assets/zoom300_3_perfume_product.png) |

### 3. Memory Savings & Consumer GPU Speed (Real-Silicon Measured)

![WarpBit Memory Reduction and Consumer GPU Efficiency](assets/showcase_vram_speed.png)

---

## Available Models

All figures below were measured directly on an **NVIDIA L4 (24 GB)** consumer-architecture GPU. Click any model name for full benchmark charts, audio players, and ready-to-drop ComfyUI workflows.

| Model | Size & GPU Needed | Measured Speed | Quality at a Glance | Download |
| :--- | :--- | :--- | :--- | :---: |
| **[Qwen4-35B-A3B](model_cards/Qwen4-35B-A3B-3.25b.md)**<br>*Text + Vision (MoE)* | `25.2 GiB` (`-76%`)<br>16–24 GB GPU (`15.7 GiB` VRAM) | **`27.1 tok/s`** decode<br>`1,493 tok/s` prefill | `92.5%` GSM8K · `84.2%` HumanEval<br>Includes `480 MiB` vision tower | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-3.25b-GGUF) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-3.25b-GGUF) |
| **[Qwen3.8-27B](model_cards/Qwen3.8-27B-2.5b.md)**<br>*Text + Vision (Dense)* | `7.75 GiB` 64L backbone (`12.7 GiB` GGUF, `-75%`)<br>**12 GB GPU** (`9.96 GiB` peak incl. vision; `13.3 GiB` all-VRAM) | **`14.8 tok/s`** decode<br>`669 tok/s` prefill | `94.1%` math agreement vs BF16<br>`4/4` verbatim vision match (`308 MiB`) | [HF](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-2.5b-GGUF) |
| **[Wan2.2-I2V-A14B](model_cards/Wan2.2-I2V-A14B-4b.md)**<br>*Dual-14B Video* | `13.4 GiB` pair (`-75%`)<br>24 GB dual-resident / 16 GB single | **`26.7 s/step`** (`480P×49f`)<br>8-step runtime LoRA | Visually near-identical to BF16<br>Includes ComfyUI workflow JSON | [HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) · [ModelScope](https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-4b-GGUF) |
| **[Z-Image-Turbo](model_cards/Z-Image-Turbo-6.5b.md)**<br>*6B Text-to-Image* | `4.8 GiB` (`-58%` DiT)<br>8 GB DiT / 16 GB full pipe | **`14.7 s`** (`1024×1024`)<br>**`96%–99%`** native speed | `99.5%` fine-detail retention<br>Crisp CN/EN text, skin & glass | [HF](https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF) · [ModelScope](https://modelscope.cn/models/jugan96/Z-Image-Turbo-WarpBit-6.5b-GGUF) |
| **[ACE-Step 1.5 XL](model_cards/ACE-Step-1.5-XL-Turbo-7.35b.md)**<br>*48 kHz Stereo Music* | `3.7 GiB` (`-53%`)<br>6–8 GB GPUs | **`0.90 s`** → 20 s stereo<br>`22×` faster than real-time | `CLAP 0.993` · Vocal diff `1.9%–7.4%`<br>Air, reverb tail & stereo intact | [HF](https://huggingface.co/Jugan1996/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) · [ModelScope](https://modelscope.cn/models/jugan96/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF) |

> [!NOTE]
> **Low-VRAM Tiered Loading**: Recommended VRAM figures above are for full GPU-resident speed. When free VRAM is below model + activation headroom (e.g. running `Wan2.2`, `Z-Image-Turbo`, or `ACE-Step` on tighter consumer GPUs), `ComfyUI-WarpBit` (`memory_mode: auto`) **automatically switches to double-buffered pinned-RAM per-layer streaming** (`disk -> pinned CPU RAM once at load -> 2-slot async GPU DMA per step`), avoiding OOM at **reduced generation speed**. For LLMs, `PLE` tables use zero-copy `mmap` and `embed`/`lm_head` support CPU chunked streaming (recommended VRAM unchanged; lower speed on CPU placement). Full MoE routed-expert dynamic hot/cold swapping is planned for the next native runtime release.

> [!NOTE]
> **Evaluation scope**: For `Qwen4-35B-A3B`, `HumanEval` (164), `ARC-Challenge` (1,172), and `GPQA-Diamond` (198) are full-set runs; `GSM8K` (200) and `MMLU-Pro` (420) are fixed-subset runs via standard `lm-evaluation-harness`.

---

## Quick Start

### Option 1 · ComfyUI 1-Click Deployment (Video / Image / Music)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lishu-Technologies/WarpBit.git ComfyUI-WarpBit
```

1. Restart ComfyUI and place any WarpBit `.gguf` file in `ComfyUI/models/unet/`.
2. Drag the ready-made workflow `.json` from any model card above (`Wan2.2`, `Z-Image-Turbo`, or `ACE-Step`) onto the ComfyUI canvas and click **Queue Prompt**.
3. On first load, `WarpBitLoaderGGUF` automatically downloads and verifies the native binary for your OS & GPU (Windows / Linux · NVIDIA / AMD).

### Option 2 · Local LLM Chat & OpenAI-Compatible API (`warpbit-chat` / `warpbit-serve`)

Run `Qwen3.8-27B` (fits **12 GB GPUs** via automatic CPU vocab placement) or `Qwen4-35B-A3B` directly on Windows & Linux NVIDIA/AMD GPUs — **zero `fla`, `causal-conv1d`, or C++ compilation required**:

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit && pip install -e ".[llm]"

# Interactive terminal chat (auto-downloads SHA-256 verified v1.1.1 native runtime & auto-loads mmproj-*.gguf)
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf

# Multimodal image query (uses companion mmproj-*.gguf automatically)
warpbit-chat --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --image photo.png --prompt "Describe this image."

# Or launch a local OpenAI-compatible HTTP server (/v1/chat/completions, supports text + image_url)
warpbit-serve --model /path/to/Qwen3.8-27B-WarpBit-T-2.5b.gguf --port 8000
```

### Option 3 · Python Adapter & Independent Verification

```python
from warpbit_runtime import ConsumerRuntime

with ConsumerRuntime() as rt:  # auto-detects GPU and fetches matching binary
    info = rt.device_info()
    print(f"Active GPU: {info.device_name} ({info.backend})")
    rt.selftest()
    rt.llm_selftest()
```

Verify parity and effective speed directly on your own GPU:

```bash
warpbit-verify --check-bandwidth --json report.json
```

---

## Supported Consumer GPUs

Prebuilt native runtimes cover **6 consumer GPU generations** across **Windows x64** and **Linux / WSL2**:

| GPU Tier | Supported Consumer Cards | What Runs Smoothly |
| :--- | :--- | :--- |
| **Entry (`6–12 GB`)** | NVIDIA RTX 20 / 30 / 40 Series (`RTX 2080 Ti`, `RTX 3060 12G`, `RTX 4070 12G`) | **`Qwen3.8-27B`** (`9.96 GiB` peak incl. vision), `ACE-Step` 48 kHz Music, `Z-Image-Turbo` DiT |
| **Mainstream (`16 GB`)** | NVIDIA RTX 40 / 50 Series · AMD Radeon RX 9000 (`RX 9070 XT`) | `Qwen3.8-27B` (all-VRAM `13.3 GiB`), `Qwen4-35B-A3B` (with RAM mmap), `Z-Image` full pipeline, `Wan2.2` single-expert |
| **Flagship (`24–32 GB`)** | NVIDIA RTX 4090 / 5090 / L4 · AMD Radeon RX 7000 (`RX 7900 XTX`) | **All 5 flagship models** including `Wan2.2` dual-14B + 8-step LoRA resident in VRAM |

<details>
<summary><b>Click to expand engineering hardware matrix (exact architectures, measured GB/s & release binaries)</b></summary>

Full per-tier benchmarks and compiler register-spill checks are documented in [docs/HARDWARE_SUPPORT.md](docs/HARDWARE_SUPPORT.md).

| Verified Silicon | Arch | Toolchain | Measured Peak | Effective Dequant (% Peak) | Release Binary |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **NVIDIA RTX 2080 Ti** | `sm_75` | CUDA 12.8 | `543 GB/s` | **478–491 GB/s** (`88%–93%`) | `win64.dll` / `sm_75.so` |
| **NVIDIA RTX 3060** | `sm_86` | CUDA 12.8 | `334 GB/s` | **327–329 GB/s** (`98%–99%`) | `win64.dll` / `sm_86.so` |
| **NVIDIA RTX 4090** | `sm_89` | CUDA 12.8 | `913 GB/s` | **852–860 GB/s** (`91%–94%`) | `win64.dll` / `sm_89.so` |
| **NVIDIA RTX 5090** | `sm_120` | CUDA 12.8 | `~1,460 GB/s` | **1,378–1,425 GB/s** (`93%–98%`) | `win64.dll` / `sm_120.so` |
| **AMD RX 7900 XTX** | `gfx1100` | ROCm 7.2 / HIP 6.4 | `~834 GB/s` | **606–649 GB/s** (`73%–78%`) | `hip_win64.dll` / `gfx1100.so` |
| **AMD RX 9070 XT** | `gfx1201` | ROCm 7.2 / HIP 6.4 | `616 GB/s` | **531–549 GB/s** (`86%–90%`) | `hip_win64.dll` / `gfx1201.so` |

</details>

---

## Need Adaptation for Your Own Models?

Beyond the 5 public models above, **Lishu Technologies** provides custom compression and hardware adaptation for private models (vertical 1B–35B fine-tunes, commercial ComfyUI / Diffusers pipelines, and 100B+ enterprise deployments).

- **Official Portal**: [https://lishudijun.com/](https://lishudijun.com/)
- **Adaptation Scope & Contact**: [Custom Model Adaptation & Services](docs/SERVICES.md)

> [!IMPORTANT]
> **Privacy & Open-Source Boundaries**: All models run 100% locally with zero telemetry or cloud callbacks. The inference adapters, ComfyUI nodes, C-ABI header (`csrc/include/warpbit_abi.h`), and verification tools in this repository are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Prebuilt native runtime binaries in GitHub Releases are free to use for running public WarpBit models (closed-source binaries; see [`NOTICE`](NOTICE)); the compression engine remains proprietary.
