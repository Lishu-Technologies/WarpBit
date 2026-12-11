<div align="center">

# ⚡ WarpBit

**Ultra-Low-Bit Register-Level CUDA Kernels for LLMs (vLLM), Video DiTs, & Flagship Image MMDiTs (Diffusers / ComfyUI)**

*Run **Qwen3.5-27B at up to `42.03 tok/s` (`38.78 tok/s` median)** inside a single **12 GB RTX 3060** via **2.5-bit Dual-Pipeline + Native MTP Speculative Decoding (`9.08 GiB` VRAM, shattering the `34.5 tok/s` memory-bandwidth wall!)**, **Qwen-Image-2512 (20B)** in **`7.30 GiB` (8 GB GPU zero-offload!)** and **`9.95 GiB` H4**, **Wan2.2-T2V-A14B (27B MoE)**, **Lightricks LTX-2 19B (Native Audio+Video)**, and **Tencent HunyuanVideo-13B** with **WarpBit v0.2 `T2.5-1024S-X10`** (98.34% of the 2.5-bit Shannon bound), and **4.125-bit Qwen3.5-9B 55.5% faster than vLLM AWQ-Marlin**.*

[![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github&labelColor=555555)](https://github.com/Lishu-Technologies/WarpBit)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?labelColor=555555)](https://huggingface.co/Jugan1996)
[![ModelScope](https://img.shields.io/badge/ModelScope-Models-624AFF?labelColor=555555)](https://modelscope.cn/profile/jugan96)
[![License](https://img.shields.io/badge/License-AGPL%203.0%20%2F%20Commercial-blue?labelColor=555555)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-12.x%20%2F%2013.x-76B900?labelColor=555555)](#installation)
[![vLLM](https://img.shields.io/badge/vLLM-0.34%2B-orange?labelColor=555555)](#quick-start)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-DiT%20Node-9b59b6?labelColor=555555)](#warpbit-dit-video--image-generation)

[**Video DiT (Wan2.2 27B MoE)**](#warpbit-dit-video--image-generation) | [**H4 Architecture**](docs/ARCHITECTURE_H4.md) | [**T2.5 Architecture**](docs/ARCHITECTURE_T25.md) | [**Pre-Quantized Models (HF)**](#pre-quantized-checkpoints) | [**Commercial Licensing**](COMMERCIAL_LICENSE.md)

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

2. **WarpBit-T2.5 (`2.5-bit` Dual-Architecture Trellis) — Hardware-Matched for Both LLMs & Video DiTs**
   - **LLM Fast-Decode Track (`256-State` De Bruijn Dual-Pipeline + Native MTP Speculative Decoding)**: Compresses **Qwen3.5-27B** into **`8.28 GiB` VRAM** (`+2.48 GiB` free KV cache, `0.00 GiB` Zero-Copy Pinned-RAM `embed_tokens`) and saturates **SMEM LSU (62.5%) || INT32 ALU (37.5%)** simultaneously at **`243–258 GB/s`** (**`24.51 tok/s`** single-token decode on RTX 3060 12 GB). Enabling **Native Qwen3.5 MTP Speculative Decoding** (`+0.79 GiB` FP16 MTP sharing Zero-Copy `embed_tokens` & H4 `lm_head` → **`9.08 GiB`** total!) shatters RTX 3060's `34.5 tok/s` raw `cudaMemcpy` bandwidth ceiling, accelerating **Qwen3.5-27B** to **`37.49 tok/s` (`k=3`) / `38.78 tok/s` median (`k=4`, peak `42.03 tok/s` on math & `40.18 tok/s` on Python — `1.59×–1.71×` lossless speedup!)**.
   - **Video DiT Ultra-Fidelity Track (`v0.2 1024-State 0-LUT NLFSR-Trellis + DiT_X10`, `csrc/t25_1024s_kernels.cu`)**: Strictly `2.500 b/w` payload with **zero disk LUTs**, reaching **`14.80 dB` weight-domain SQNR (`98.34%` of the `15.05 dB` Shannon bound)**. Because Video DiTs operate on huge spatiotemporal batches (`M = 8K–32K`, cuBLAS Tensor Core bound), decompression is `< 5%` of step time — delivering **`+4.74 dB` Video PSNR** on `LTX-2 19B` (`2.4×` faster than H4!), and slashing weighted RMSE on `HunyuanVideo-13B` (`20.83% -> 15.70%`) and `Wan2.2 27B MoE` (`20.13% -> 17.27%`) with virtually zero speed penalty!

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

### 2. WarpBit-T2.5: Running `Qwen3.5-27B` on a Single 12 GB GPU at `24.5 tok/s`

Evaluated on a frozen 8,192-token mixed technical & fiction benchmark panel (`panel.json`) and live `vLLM 0.34.0`:

| Model & Format | GPU Weights | Fits Single 12 GB GPU? | Decode Speed (`B=1`, 1K / 4K) | Tech NLL (↓) | Tech Top-1 (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-27B` Unquantized BF16 | `50.10 GiB` | No *(needs 80 GB)* | — | `1.3775` | `67.48%` |
| **`Qwen3.5-27B` WarpBit-T2.5 (`256-state` Dual-Pipe)** | **`8.28 GiB`** | **Yes (+2.48 GiB free KV!)** | **`24.51 / 23.81 tok/s`** | **`1.4987`** | **`65.11%`** |
| `Qwen3.5-9B` Unquantized BF16 | `19.31 GiB` | No | — | `1.5563` | `64.58%` |
| `Qwen3.5-9B` GGUF Q4_K_M | `5.78 GB` | Yes | — | `1.5740` | `64.36%` |

> **Key Takeaway:** A **27B model compressed with WarpBit-T2.5 (256-state Dual-Pipeline)** fits comfortably inside a single 12 GB RTX 3060 at **`24.5 tok/s`** (baseline) and **outperforms an unquantized 19.3 GB BF16 9B model** on both perplexity and Top-1 accuracy. *(Why 256-state for `B=1` LLMs vs 1024-state for Video DiTs? See [`docs/ARCHITECTURE_T25.md`](docs/ARCHITECTURE_T25.md#5-warpbit-v02-1024-state-0-lut-nlfsr-trellis-t25-1024s--dit_x10-for-video-dits) for the hardware SMEM/register analysis.)*

#### 2b. Breaking the Memory-Bandwidth Ceiling: `Qwen3.5-27B-WarpBit-T2.5` + Native MTP Speculative Decoding (RTX 3060 12 GB)

At `8.35 GiB` active weights on an RTX 3060 (`288 GB/s` practical `cudaMemcpy` ceiling), standard autoregressive (`B=1`) decoding hits a hard physics wall at `34.5 tok/s`. By attaching Qwen3.5-27B's official **Native MTP layer** (`mtp_fp16.safetensors`, `0.79 GiB`) while **zero-cost sharing** the target's Zero-Copy `embed_tokens` and 4.125-bit H4 `lm_head`, WarpBit verifies `1+k` tokens in a single weight read (`9.08 GiB` total GPU weights, **100% lossless target distribution**):

| Mode (vLLM 0.34.0 + FULL CUDA Graph) | Total GPU Weights | Chinese Tech | Python Code | English Science | Math Reasoning | **4-Task Median** | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`k=0`, no spec)** | `8.35 GiB` | `24.30 tok/s` | `24.47 tok/s` | `24.20 tok/s` | `24.53 tok/s` | **`24.39 tok/s`** | `1.00×` |
| **Native MTP (`k=2`)** | `9.08 GiB` | `32.51 tok/s` | `35.10 tok/s` | `32.54 tok/s` | `32.39 tok/s` | **`32.52 tok/s`** | **`1.33×`** |
| **Native MTP (`k=3`, All-Round Best)** | `9.08 GiB` | `35.24 tok/s` | `39.74 tok/s` | **`34.16 tok/s`** | `40.53 tok/s` | **`37.49 tok/s`** | **`1.54×`** |
| **Native MTP (`k=4`, Highest Peak)** | `9.08 GiB` | **`37.39 tok/s`** | **`40.18 tok/s`** | `30.93 tok/s` | **`42.03 tok/s`** | **`38.78 tok/s`** | **`1.59×` (Peak `1.71×`!)** |

---

## 🎬 WarpBit-DiT: Video & Flagship Image Generation (Qwen-Image-2512 20B / Wan2.2 27B / LTX-2 19B / HunyuanVideo-13B on 8–12 GB GPUs)

<img src="docs/assets/warpbit_qwen_image_2512_dorm_proof.png" alt="Qwen-Image-2512 20B Live RTX 3060 12GB Output (WarpBit-H4 9.95 GiB vs WarpBit v0.2 T2.5-X10 7.30 GiB)" width="100%" />

<br>

<img src="docs/assets/warpbit_qwen_image_2512_grid_surgery.png" alt="Qwen-Image-2512 Block 0 img_mod.1 +78 MiB Surgical Fix Eliminating 16px Skin Grids" width="100%" />

<br>

<img src="docs/assets/warpbit_wan22_dit_proof_en.png" alt="Wan2.2-T2V-A14B 27B MoE Live RTX 3060 12GB Output (WarpBit-H4 vs WarpBit-T2.5)" width="100%" />

<br>

<img src="docs/assets/warpbit_wave2_ltx2_hunyuan_proof_en.png" alt="LTX-2 19B Native Audio+Video and HunyuanVideo-13B Live RTX 3060 12GB Proof" width="100%" />

WarpBit's zero-LUT register-level kernels extend natively to large spatiotemporal **Diffusion Transformers** (**Qwen-Image-2512 20B**, **Wan2.2-A14B MoE**, **Lightricks LTX-2 19B Audio+Video**, **Tencent HunyuanVideo-13B**, **Wan2.1-14B**, **FLUX**, **CogVideoX**):

- **Denoising-Trajectory Protection + Native BF16 FWHT/GEMM + `+78 MiB` Block-0 Outlier Gate Surgery**: Automatically preserves trajectory-sensitive `AdaLN / time_embedder / scale_shift_table / patch_embedding / proj_out` layers (`< 2.9%` of weights), executes native BF16 FWHT + BF16 GEMM (`+21%` faster on `Qwen-Image-2512`, zero FP16 underflow!), and protects `Qwen-Image`'s `transformer_blocks.0.img_mod.1` (`+78 MiB = 0.28%`) where 400× `silu(temb)` spikes otherwise cause `620%` error and 16×16 skin grids — jumping `t=0.05` cosine similarity from **`0.501 → 0.9969`** (`H4`) / **`0.462 → 0.9960`** (`T2.5-X10`) and dropping 16px FFT grid spikes from **`12.70× → 0.83×`**!
- **Single Shared Scratch Buffer (`~141 MB`)**: Zero per-layer FP16 dequant spikes and only **+3.9% to +5.1% compute overhead** over ideal FP16 cuBLAS Tensor Core GEMM on Wan 14B large-M shapes (`M=8192..16384`).
- **One Repo = Diffusers + Zero-Compile Windows ComfyUI**: Clone `Lishu-Technologies/WarpBit` straight into `ComfyUI/custom_nodes/WarpBit` (includes bit-exact Pure-PyTorch GPU fallback for Windows users with zero `nvcc`/Visual Studio required!) to unlock **`WarpBit DiT Loader`** for **Qwen-Image-2512**, **Wan2.2**, **LTX-2 19B**, and **HunyuanVideo-13B**.

### Verified Single RTX 3060 12 GB Image & Video DiT Matrix (Zero Per-Block CPU Offload!)

| Model & Architecture | Original BF16 | WarpBit Variant | GPU Weights | Peak Denoise VRAM | Verified Quality / Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen-Image-2512`** *(20B Flagship Image MMDiT)* | `38.06 GiB` | **`WarpBit-H4`** *(4.125-bit)* | **`9.95 GiB`** | **`10.70 GiB`** | **Single 12 GB GPU** *(`t=0.05` cos `0.9969`, 16px grid `1.02×`, `-21%` latency!)* |
| **`Qwen-Image-2512`** *(20B Flagship Image MMDiT)* | `38.06 GiB` | **`v0.2 T2.5-1024S-X10`** | **`7.30 GiB`** | **`8.06 GiB`** | **Single 8 GB+ GPU** *(`t=0.05` cos `0.9960`, 16px grid `0.83×`, `-80.8%` VRAM!)* |
| **`Wan2.2-T2V-A14B`** *(27B MoE Dual-14B)* | `53.2 GiB` | **`WarpBit-H4`** *(4.125-bit)* | **`7.26 GiB/expert`** | **`9.55 GiB`** | **Single 12 GB GPU** (Flagship reference) |
| **`Wan2.2-T2V-A14B`** *(27B MoE Dual-14B)* | `53.2 GiB` | **`v0.2 T2.5-1024S-X10`** | **`5.20 GiB/expert`** | **`~7.6 GiB`** | **Single 8 GB+ GPU** *(RMSE `20.13% -> 17.27%`!)* |
| **`Lightricks LTX-2 19B`** *(Native Audio+Video)* | `37.76 GiB` | **`WarpBit-H4`** *(4.125-bit)* | **`9.50 GiB`** | **`10.80 GiB`** | **Single 12 GB GPU** *(+ 24kHz Stereo Audio!)* |
| **`Lightricks LTX-2 19B`** *(Native Audio+Video)* | `37.76 GiB` | **`v0.2 T2.5-1024S-X10`** | **`7.09 GiB`** | **`~8.4 GiB`** | **Single 10–12 GB GPU** *(Video PSNR `+4.74 dB` -> `24.03 dB`, 2.4× faster than H4!)* |
| **`Tencent HunyuanVideo-13B`** *(MMDiT)* | `25.64 GiB` | **`WarpBit-H4`** *(4.125-bit)* | **`6.71 GiB`** | **`8.90 GiB`** | **Single 12 GB GPU** *(3.1 GiB spare!)* |
| **`Tencent HunyuanVideo-13B`** *(MMDiT)* | `25.64 GiB` | **`v0.2 T2.5-1024S-X10`** | **`5.27 GiB`** | **`~7.4 GiB`** | **Single 8 GB+ GPU** *(RMSE `20.83% -> 15.70%`!)* |

```bash
# 1. Stream-quantize any Qwen-Image-2512 / Wan2.2 / LTX-2 / HunyuanVideo checkpoint (< 3 GiB host RAM, zero mmap!)
python -m warpbit.dit.quantize --src ./Qwen-Image-2512/transformer --out ./Qwen-Image-2512-T25/transformer --mode t25_x10

# 2. Run flagship Image & Video DiTs on a single 8–12 GB GPU (zero CPU block offload!)
python examples/run_qwen_image_12gb.py --base-dir ./Qwen-Image-2512 --dit-ckpt ./Qwen-Image-2512-T25/transformer
python examples/run_wan22_a14b_12gb.py --high-ckpt ./Wan22-H4/transformer --low-ckpt ./Wan22-H4/transformer_2
python examples/run_ltx2_19b_12gb.py --dit-ckpt ./LTX2-H4/transformer
python examples/run_hunyuan13b_12gb.py --dit-ckpt ./Hunyuan13B-H4/transformer
```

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

All **10 public checkpoints** follow the unified canonical naming `<BaseModel>-WarpBit-<Tier>` and are mirrored 1:1 on both **Hugging Face** and **ModelScope** (weights licensed under **Apache-2.0**):

| Checkpoint | Format | GPU Weights | Target Hardware & Highlight | Links (HF / ModelScope) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3.5-27B-WarpBit-T2.5`** | **`2.625-bit` 256-State Dual-Pipe + Native MTP** | **`8.28 GiB`** *(`9.08 GiB` w/ MTP)* | Single 12 GB+ GPUs (**`24.5 → 42.03 tok/s`** w/ MTP!) | [🤗 HF](https://huggingface.co/Jugan1996/Qwen3.5-27B-WarpBit-T2.5) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen3.5-27B-WarpBit-T2.5) |
| **`Qwen3.5-9B-WarpBit-H4`** | `4.125-bit` H4-G128-GPTQ | `4.59 GiB` | 8–16 GB+ GPUs (`+55.5%` faster than AWQ-Marlin) | [🤗 HF](https://huggingface.co/Jugan1996/Qwen3.5-9B-WarpBit-H4) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen3.5-9B-WarpBit-H4) |
| **`Qwen-Image-2512-WarpBit-H4`** | `4.125-bit` Native BF16 + Block-0 Surgery | `9.95 GiB` *(10.70 GiB peak)* | Single 12 GB+ GPUs (`t=0.05` cos `0.9969`, zero grid!) | [🤗 HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-H4) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen-Image-2512-WarpBit-H4) |
| **`Qwen-Image-2512-WarpBit-T2.5`** | `v0.2` `T2.5-1024S-X10` + Block-0 Surgery | `7.30 GiB` *(8.06 GiB peak)* | Single **8 GB+** GPUs (`-80.8%` VRAM, cos `0.9960`!) | [🤗 HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-T2.5) · [ModelScope](https://modelscope.cn/models/jugan96/Qwen-Image-2512-WarpBit-T2.5) |
| **`Wan2.2-T2V-A14B-WarpBit-H4`** | `4.125-bit` DiT H4 + AdaLN Protection | `7.26 GiB/expert` *(9.55 GiB peak)* | Single 12 GB+ GPUs (zero block offload) | [🤗 HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-H4) · [ModelScope](https://modelscope.cn/models/jugan96/Wan2.2-T2V-A14B-WarpBit-H4) |
| **`Wan2.2-T2V-A14B-WarpBit-T2.5`** | `v0.2` `T2.5-1024S-X10` (0-LUT + All-40 XAttn H4) | `5.20 GiB/expert` *(~7.6 GiB peak)* | Single **8 GB+** GPUs (`5.1×` shrink, RMSE `17.27%`) | [🤗 HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-T2.5) · [ModelScope](https://modelscope.cn/models/jugan96/Wan2.2-T2V-A14B-WarpBit-T2.5) |
| **`LTX-2-19B-WarpBit-H4`** | `4.125-bit` Audio+Video Joint DiT | `9.50 GiB` *(10.80 GiB peak)* | Single 12 GB+ GPUs (+ 24kHz Stereo Audio) | [🤗 HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-H4) · [ModelScope](https://modelscope.cn/models/jugan96/LTX-2-19B-WarpBit-H4) |
| **`LTX-2-19B-WarpBit-T2.5`** | `v0.2` `T2.5-1024S-X10` Audio+Video Joint DiT | `7.09 GiB` *(~8.4 GiB peak)* | Single 10–12 GB+ GPUs (`24.03 dB` PSNR, `2.4×` faster!) | [🤗 HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-T2.5) · [ModelScope](https://modelscope.cn/models/jugan96/LTX-2-19B-WarpBit-T2.5) |
| **`HunyuanVideo-13B-WarpBit-H4`** | `4.125-bit` MMDiT H4 | `6.71 GiB` *(8.90 GiB peak)* | Single 12 GB+ GPUs (3.1 GiB spare) | [🤗 HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-H4) · [ModelScope](https://modelscope.cn/models/jugan96/HunyuanVideo-13B-WarpBit-H4) |
| **`HunyuanVideo-13B-WarpBit-T2.5`** | `v0.2` `T2.5-1024S-X10` MMDiT | `5.27 GiB` *(~7.4 GiB peak)* | Single **8 GB+** GPUs (RMSE `15.70%`) | [🤗 HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-T2.5) · [ModelScope](https://modelscope.cn/models/jugan96/HunyuanVideo-13B-WarpBit-T2.5) |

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

# Serve WarpBit-T2.5 (27B inside 12 GB VRAM, 24.5 tok/s baseline)
warpbit serve /path/to/Qwen3.5-27B-WarpBit-T2.5 \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.95 \
  --language-model-only

# Serve WarpBit-T2.5 + Native MTP Speculative Decoding (37.5–42.0 tok/s on RTX 3060 12 GB!)
warpbit serve /path/to/Qwen3.5-27B-WarpBit-T2.5 \
  --host 0.0.0.0 --port 8000 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --max-model-len 832 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 \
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

# Extreme 2.5-bit 1024-state 0-LUT 1-IMUL + Full 64-Layer Cholesky LDLQ quantization (v0.2)
python quant/cloud_quantize_qwen35_27b_v02_1imul_ldlq.py

# Legacy v0.1 256-state Dual-Pipeline Bitshift Trellis quantization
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
