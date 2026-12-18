<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo_light.svg" width="340" alt="WarpBit">
</picture>

### Data-free 1.25–4.125-bit inference kernels for LLMs, MoEs & video DiTs
### on consumer NVIDIA / AMD GPUs and domestic accelerators

[![CI](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.8.0-0ea5e9.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-AGPL_3.0_%2F_Commercial-2563eb.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173684.svg)](https://doi.org/10.5281/zenodo.25173684)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-29_Checkpoints-f59e0b.svg)](https://huggingface.co/Jugan1996)

[Quick Start](#quick-start) · [v0.8 Architecture](docs/ARCHITECTURE_V8.md) · [Integrations & Plugin SDK](docs/INTEGRATIONS.md) · [Model Zoo](docs/MODEL_ZOO.md) · [Hardware Matrix](docs/HARDWARE.md) · [Multi-GPU DPxEP](docs/MULTI_GPU_EP.md) · [Benchmarks](results/README.md) · [中文](README_zh.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_v07_dark.png">
  <img src="docs/assets/hero_v07_light.png" width="100%" alt="WarpBit v0.7 Verified Silicon Footprint and Throughput">
</picture>

| 27B on 12 GB GPU | 415 tok/s on RTX 3060 | 328B on one 96 GB card | NVIDIA · AMD · 6 domestic chips |
| :--- | :--- | :--- | :--- |
| 8.14 GiB (2.50 b/w), 22.4 tok/s | Qwen3.5-9B H4 (4.125 b/w), B=16 | GLM-5.3 v0.7, 46.8 tok/s, PPL 5.43 | Native backends, cross-chip PPL ±0.003 |

*Data-free QTIP-style TCQ & H4 register-level inference system (no calibration set, no post-hoc distillation; quantizer closed-source). All figures above are generated directly from raw logs via [`docs/assets/make_figures.py`](docs/assets/make_figures.py).*

---

## Quick Start

**Requirements**: Linux / WSL2, NVIDIA CUDA 12.x/13.x (`sm_80`–`sm_120`) or AMD ROCm 6.4+/7.x / Hygon DTK 25.04+ (`gfx1100`, `gfx1201`, `gfx936`), Python >= 3.10, PyTorch >= 2.5, Triton >= 3.0 (Linux), vLLM >= 0.30 (tested on 0.34). Source editable install (`-e .`) is required so `warpbit build` locates `csrc/`.

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git && cd WarpBit
pip install --no-build-isolation -e .
warpbit build && warpbit doctor
```

```bash
# List all 29 checkpoints, inspect hardware recommendations (JSON-ready for Agents), & pull
warpbit doctor --json
warpbit models
warpbit pull qwen3.8-27b --source ms

# One-shot CLI / Agent prompt execution (stdin piping & --json supported)
warpbit run qwen3.8-27b "Explain Rand-Sign H_128 in two sentences." --json

# Serve OpenAI-compatible vLLM API (plugs into Dify, Open WebUI, LangChain, Cursor, AI Agents)
warpbit serve qwen3.8-27b --auto-pull --host 0.0.0.0 --port 8000 --max-model-len 4096

# Inspect hardware backends (`warpbit.backends` plugin ABI) & run unit tests
warpbit backends && pytest -v tests/unit
```

See **[`docs/INTEGRATIONS.md`](docs/INTEGRATIONS.md)** for OpenAI SDK / LangChain / Dify snippets, Dockerfiles (`docker/`), and the third-party hardware backend plugin SDK (`entry-points."warpbit.backends"`).

---

## Architecture Overview

```mermaid
flowchart LR
    C["Data-Free Checkpoint\n(H4 / 256S / 1024S / v0.7)"] --> L["WarpBit Loader\n& 384B VaultKey"]
    L --> K1["H4-Chirp Tensor Core\n4.125 b/w eff."]
    L --> K2["256S Dual-Pipe / 1024S TCQ\n1.25–2.50 b/w eff."]
    L --> K3["Universal DP x EP MoE\nlibwarpbit_ep.so"]
    L --> K4["WarpInf-F2 KV Cache\nBounded Tier-1 + NVMe"]
    K1 & K2 & K3 & K4 --> B1["Open-Source Runtime (AGPL-3.0)\nNVIDIA CUDA · AMD ROCm/HIP · Hygon HIP"]
    K1 & K2 & K3 & K4 --> B2["Commercial Backends\n6 Domestic Accelerators & Trillion-Param Clusters"]
    B1 --> S["vLLM · Diffusers · ComfyUI"]
```

Three hardware-matched quantization tracks plus tiered context:
- **v0.8 Full-Stack (`Rand-Sign H_128` + `ShortChain-16` + Zero-Data Outlier Guard, `2.166 / 2.666 b/w`)**: Single-pass `Rand-Sign H_128` rotation, independent 16-step / 32-weight trellis chains (`zero-s0`, `per-row sc_row`, zero cross-lane shuffles, 16 KB SMEM/LDS), and standalone zero-JIT `libwarpbit_v08.so` zero-leakage salient-column protection (`-73.65%` 2.0b PPL drop at `+8.33%` latency overhead on RTX 3060; see [`docs/ARCHITECTURE_V8.md`](docs/ARCHITECTURE_V8.md)).
- **H4-Chirp (`4.125 b/w` effective)**: Register-only `H_128` rotation + zero-LUT Tensor Core GEMM compressing 100% of linears, embeddings, and `lm_head` (`csrc/h4_kernels.cu`).
- **256S Dual-Pipe (`2.00 / 2.50 b/w`)**: 4-thread-per-group SMEM+ALU overlapped trellis decoder (`csrc/f2_256s_dualpipe.cu`) for 27B–31B dense LLMs on 12 GB GPUs.
- **1024S TCQ & v0.7 Ultra-Lean (`1.25 / 1.75 / 2.25 b/w` in v0.6; `~2.006 b/w` in v0.7)**: Single-pass `Rand-Sign H_128` + `zero-s0` + per-row FP16 scale (`sc_row`) paired with portable CUDA/HIP `DP x EP` MoE kernels (`csrc/warpbit_universal_ep.cu`, `warpbit/v7_ep.py`).
- **WarpInf-F2 Tiered Context (`csrc/warpinf_f2_kv.cu`)**: Bounded Tier-1 GPU 2-bit/4-bit rotated KV pool + `O(N/page)` Quest-style per-channel min/max routing (Tang et al., ICML 2024) + Tier-2 pinned-RAM / NVMe `os.pread` spillover (`0.506 ms` 1M-token single-layer scan, 5/5 recall at `alpha=1.0`).

---

## Flagship Model Highlights

Full 29-checkpoint catalog (including nominal + effective bitrates and all 16 video/image DiT models): **[`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md)**.

| Model | Effective Bitrate | GPU Weights | Verified Result | Links |
| :--- | :---: | :---: | :--- | :---: |
| **DeepSeek-V4.1-Flash 763B** (v0.7) | 2.003 b/w + CPU Engram | 134.80 GiB | 8x Hygon DCU: WT2 PPL 4.53, 160.8 tok/s (`EP=8`), 212.7 tok/s (`DP2xEP4`, 1.526T) | [HF](https://huggingface.co/Jugan1996/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) |
| **GLM-5.3-Flash 328B** (v0.7) | 2.006 b/w + H4 | 76.37 GiB | Single 96 GB Blackwell: 46.76 tok/s, WT2 PPL 5.43 · 8x DCU `DP4xEP2` (1.312T): 247.2 tok/s | [HF](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-v0.7-T2.0) |
| **Qwen3.5-122B-A10B** (T1.5) | 1.75 b/w + H4 | 26.92 GiB | Single 96 GB Blackwell: 105.06 tok/s, WT2 PPL 7.19 · AMD W7900D 48G: 38.61 tok/s | [HF](https://huggingface.co/Jugan1996/Qwen3.5-122B-A10B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen3.5-122B-A10B-WarpBit-T1.5) |
| **Qwen3.8-27B** (256S Dual-Pipe) | 2.50 b/w | 8.14 GiB | Single RTX 3060 12 GB: 22.42 tok/s, WT2 PPL 8.13 | [HF](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) · [MS](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) |
| **Qwen4-35B-A3B** (56.8B, T1.5) | 1.75 b/w + CPU PLE | 8.84 GiB | Single RTX 3060 12 GB: 37.0 tok/s B=1; 60.27 tok/s MTP (greedy-equiv. vs quant B=1), PPL 9.90 | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-T1.5) |
| **FLUX.2-dev 32B DiT** (v6 F2-X10) | 2.50 b/w + SageAttn | 8.97 GiB | Single RTX 3060 12 GB: 11.35 s/pass (6.69x shrink, cos 0.99948) | [HF](https://huggingface.co/Jugan1996/FLUX.2-dev-WarpBit-T2.5) · [MS](https://modelscope.cn/models/jugan96/FLUX.2-dev-WarpBit-T2.5) |

<details>
<summary><strong>DiT Visual Proofs & Python Quick Snippets (DiT Full-Turbo + WarpInf-F2)</strong></summary>

```python
from warpbit.dit import load_warpbit_dit_into_module, set_dit_fast_fp16_acc, warpbit_sage_sdpa_context
from warpbit.v6 import WarpInfF2Engine

set_dit_fast_fp16_acc(True)  # GeForce FP16-acc with max(|x|)<=8.0 spike guard
with warpbit_sage_sdpa_context(enabled=True):
    out = transformer(...)

inf_ctx = WarpInfF2Engine.for_warpbit_model(
    ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=256,
    bits_mode=2, tier2_mode="nvme_pread",  # bounded Tier-1 VRAM + NVMe spillover
)
```

| Qwen-Image-2512 (6.40 GiB, 8 GB GPU Ready) | Wan2.2 27B Video DiT (4.56 GiB/expert) |
| :---: | :---: |
| <img src="docs/assets/warpbit_qwen_image_2512_dorm_proof.png" width="100%" alt="Qwen-Image-2512 Proof"> | <img src="docs/assets/warpbit_wan22_dit_proof_en.png" width="100%" alt="Wan2.2 DiT Proof"> |

</details>

---

## Hardware Support Summary

Full silicon telemetry, 8x Hygon DCU trillion-parameter runs, and scope disclosures: **[`docs/HARDWARE.md`](docs/HARDWARE.md)** · **[`docs/MULTI_GPU_EP.md`](docs/MULTI_GPU_EP.md)**.

| Platform Family | Open-Source CUDA / HIP | Commercial Native Backend | Live Verified Highlights |
| :--- | :---: | :---: | :--- |
| **NVIDIA Ampere / Ada / Blackwell** (`sm_80`–`sm_120`) | Yes | Optional | RTX 3060 / 4090 / 5070 / 5090 / A100 / PRO 6000 96G (up to 1,466 GB/s H4) |
| **AMD RDNA 3 / RDNA 4 / CDNA** (`gfx1100`, `gfx1201`) | Yes | Optional | RX 7900 XTX / W7900D 48G (125B 38.6 tok/s) / RX 9070 XT (1.90x vs rocBLAS) |
| **Hygon DCU BW** (`gfx936`, Wave64) | Yes (`build_hip.sh`) | Yes (v4 LDS + Trillion Cluster) | Single 8-card node: 2x763B (1.526T) 212.7 tok/s; 4x328B (1.312T) 247.2 tok/s |
| **Ascend 910B2 · MetaX · Iluvatar · Moore Threads · Enflame** | PyTorch EP ref. | Yes (Native Backends) | Identical Qwen3-8B H4 weights across 4 silicon stacks: WT2 PPL 12.9635–12.9665 (Δ < 0.003) |

---

## Documentation & Raw Telemetry

- **Architecture & Methods**: [`docs/ARCHITECTURE_V6.md`](docs/ARCHITECTURE_V6.md) · [`docs/MULTI_GPU_EP.md`](docs/MULTI_GPU_EP.md) · [`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md)
- **Raw Verification Logs**: [`results/README.md`](results/README.md) (`results/v0.6/` & `results/v0.7/` unmodified JSON logs)
- **Sister Project**: [`Lishu-Technologies/WarpVec`](https://github.com/Lishu-Technologies/WarpVec) (zero-codebook `__popc` vector compression)

---

## Licensing & Commercial Tiers

- **Community / Open-Source (Free under [GNU AGPL-3.0-or-later](LICENSE))**: Personal use, academic research, reproducible benchmarking, and open-source integration across NVIDIA CUDA, AMD ROCm/HIP, and Hygon HIP reference kernels.
- **Commercial / Enterprise ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md))**: Required for **closed-source commercial products**, **paid/hosted inference API services** without AGPL-3.0 disclosure, **6 domestic AI accelerator native backends & trillion-parameter clusters**, the private data-free quantizer factory, and the hardened binary WarpBit Vault SDK (note: the OSS `VaultKey` in `warpbit/v6/f2_fastreg.py` provides deterministic keyed codebook obfuscation, not standalone cryptographic DRM).
- **Upstream Model Licenses**: Pre-quantized derivative checkpoints remain governed by their respective upstream base-model licenses (see [`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md#4-upstream-model-licenses--methodological-notes)).
- **Contact (7-day PoC / licensing)**: [founder@lishudijun.com](mailto:founder@lishudijun.com) · WeChat: `MG31t96` · Portal: [github.lishudijun.com](https://github.lishudijun.com)
