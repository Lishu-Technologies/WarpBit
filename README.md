<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo_light.svg" width="340" alt="WarpBit">
</picture>

### Zero-external-data 1.25–4.125-bit inference kernels for LLMs, Hybrid Mamba-2+MoEs & video DiTs
### on NVIDIA CUDA (`sm_75`–`sm_120`), AMD ROCm/HIP, Hygon DCU & domestic accelerators

[![CI](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml/badge.svg)](https://github.com/Lishu-Technologies/WarpBit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.9.0-0ea5e9.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-AGPL_3.0_%2F_Commercial-2563eb.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173684.svg)](https://doi.org/10.5281/zenodo.25173684)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-31_Checkpoints-f59e0b.svg)](https://huggingface.co/Jugan1996)

[What's New in v0.9](#whats-new-in-warpbit-v090) · [Quick Start](#quick-start) · [v0.8 Architecture](docs/ARCHITECTURE_V8.md) · [Integrations & Plugin SDK](docs/INTEGRATIONS.md) · [Model Zoo](docs/MODEL_ZOO.md) · [Hardware Matrix](docs/HARDWARE.md) · [Multi-GPU DPxEP](docs/MULTI_GPU_EP.md) · [Benchmarks](results/README.md) · [中文](README_zh.md)

</div>

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_v07_dark.png">
  <img src="docs/assets/hero_v07_light.png" width="100%" alt="WarpBit v0.7 Verified Silicon Footprint and Throughput">
</picture>

| 30B Hybrid Mamba-2+MoE on 12 GB | 415 tok/s on RTX 3060 | 328B on one 96 GB card | NVIDIA · AMD · Hygon · 6 domestic chips |
| :--- | :--- | :--- | :--- |
| Nemotron-30B-A3B: 10.90 GiB peak, **114.5 tok/s** (L4) | Qwen3.5-9B H4 (4.125 b/w), B=16 | GLM-5.3 v0.7, 46.8 tok/s, PPL 5.43 | Single-source CUDA/HIP + commercial native SDKs |

*Zero-external-data QTIP-style TCQ & H4 register-level inference system (v0.6–v0.8 strictly data-free; v0.9 adds pure model self-generated BlockLDLQ + KL-FT, quantizer closed-source). All figures & tables are backed by raw JSON logs in [`results/`](results/README.md).*

---

## What's New in WarpBit v0.9.0

1. **Multi-GPU Fused Hybrid Mamba-2 + NoPE GQA + Top-K MoE Runtime (`libwarpbit_nemotron.so` & Multi-Tier `2.00b / 2.50b / H4` MoE)**:
   - Written 100% on `csrc/warpbit_compat.h` (`build.sh` for NVIDIA CUDA `sm_75–sm_120`, `build_hip.sh` for AMD ROCm/HIP `gfx1100–gfx942` & Hygon DCU `gfx926/928/936`).
   - Runs [`Nemotron-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (31.4B Hybrid Mamba-2 + 128E MoE) **without compiling `mamba-ssm` or `causal-conv1d`**, automatically patching 4 upstream bugs in NVIDIA's `modeling_nemotron_h.py`:
     - **`12 GB Consumer` ([`Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5`](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5))**: `10.72 GiB` disk / **`10.90 GiB` peak graph VRAM**, **`114.45 tok/s`** (`112.50` sustained, `8.70×` speedup, `20/20` bit-exact parity) on `NVIDIA L4`, `WT2=12.02`, `GSM8K-30=90.0% (27/30)`.
     - **`24 GB Flagship` ([`Nemotron-Cascade-3-30B-A3B-WarpBit-H4`](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-H4))**: `17.48 GiB` disk / **`17.73 GiB` peak graph VRAM**, **`58.33 tok/s`** (`69.2%` L4 HBM, `20/20` bit-exact parity), `WT2=9.26`, `ARC-E=78.4%`, `MMLU=53.9%`.
2. **17-Model `Qwen2.5-7B-Instruct` External Baseline Showdown (Strict Statistical Rigor · Raw JSON: [`results/v0.9/`](results/v0.9/README.md))**:
   - All 17 models evaluated on the exact same frozen harness (`WT2-test 146×2048`, `C4-val 64×2048`, `ARC-C N=500`, `ARC-E N=500`, `MMLU N=570`, `HellaSwag N=300`, `GSM8K N=100`; binomial `1-SE ≈ 1–3%`), with **same-GPU `NVIDIA L4` `B=1` speeds** strictly separated from cross-GPU runs:

   | Model / Quantizer | Disk | L4 `B=1` Speed | WT2 ↓ | C4 ↓ | Avg-4 ↑ *(ARC/MMLU/GSM8K)* | Avg-5 ↑ *(+HellaSwag)* | External Calib? |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **BF16 Reference** | 14.19 GiB | 16.8 tok/s | **7.46** | **11.99** | 86.53% | 82.49% | None |
   | **WarpBit H4-v0.9 (LDLQ+KL-FT)** | **3.66 GiB** | **58.7 tok/s** | 7.97 | 12.88 | **87.15%** *(BF16 parity)* | **83.18%** *(BF16 parity)* | **Zero (self-gen)** |
   | EXL2 `4.25bpw` / Official `AWQ-4bit` | 4.65 / 5.19 GiB | 55.1 / — tok/s | 7.68 / 7.85 | 12.36 / 12.56 | 84.32% / 84.88% | 80.99% / 80.97% | External |
   | **WarpBit v0.9 2.5b (BlockLDLQ)** | **2.64 GiB** | **65.1 tok/s** | 8.78 | 13.71 | **86.80%** *(BF16 parity)* | **82.50%** *(BF16 parity)* | **Zero (self-gen)** |
   | GGUF `i1-IQ2_M` (`llama.cpp` imatrix) | 2.59 GiB | 68.7 tok/s | **8.06** | **13.07** | 82.17% *(−4.63 pt)* | — | External imatrix |
   | **WarpBit v0.9 2.29b (+ KL-FT)** | **2.26 GiB** | **70.5 tok/s** | 9.40 | 14.73 | **81.89%** | **78.38%** | **Zero (self-gen)** |
   | GGUF `i1-IQ2_XS` / EXL2 `2.00bpw` | 2.30 / 3.11 GiB | 76.3 / 85.4 tok/s | 9.01 / 13.08 | 14.36 / 18.97 | 80.35% / 43.19% | — / 46.55% | External |

   - *Statistical rigor & Pareto disclosure*: Differences within ~1.3 SE on `N=100` GSM8K / Avg-5 (`H4-v0.9 83.18%` and `2.5b 82.50%` vs `BF16 82.49%`) represent **statistical parity with BF16**, not "beating BF16". Against GGUF `i1-IQ2_M` at ~2.6 GiB, WarpBit trades ~5% `B=1` speed (`65.1 vs 68.7 tok/s`) and ~0.7 PPL (`8.78 vs 8.06`) for **+4.63 pt downstream reasoning** with zero external calibration data (aligning with TASA 2026's *Perplexity Illusion*). We also honestly document that P3 homologous-delta shrinkage priors failed ablation against isotropic identity ridge (`3.008%` vs `4.695–6.680%` NMSE) and are archived.
3. **VaultKey v2 AEAD (`warpbit/vault_v2.py`) + Cone-Decentered Zero-Copy Q4 Embed + Domestic `Tail-Biting SC16`**:
   - **VaultKey v2**: `scrypt` + `HKDF-SHA256` per-matrix domain separation, key-by-value `Rand-Sign H_128` (`+1.53 µs`, `<1%` decode latency), and 4 MiB chunked `ChaCha20-Poly1305` `.wbv2` AEAD with header-bound AAD & strict downgrade rejection.
   - **L2-D1-001 Cone-Decentered Q4 Embeddings**: `19.71 dB` SQNR at **`0.00 GiB` GPU VRAM** (`launch_h4_embed_decentered_fp16`).
   - **Tail-Biting `ShortChain-16` (WAVA-3, Domestic Accelerators)**: Circular `s_start == s_end` Viterbi recovers **`+1.398 dB`** (`10.326 -> 11.724 dB`) at 0 extra bits while keeping 16-step independent chains SRAM-friendly.

---

## Quick Start

**Requirements**: Linux / WSL2, NVIDIA CUDA 12.x/13.x (`sm_75`–`sm_120`), AMD ROCm 6.4+/7.x (`gfx1100`, `gfx1101`, `gfx1200`, `gfx1201`, `gfx90a`, `gfx942`), or Hygon DTK 25.04+ (`gfx926`, `gfx928`, `gfx936`), Python >= 3.10, PyTorch >= 2.5, Triton >= 3.0 (Linux), vLLM >= 0.30 (tested on 0.34). Source editable install (`-e .`) is required so `warpbit build` locates `csrc/`.

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git && cd WarpBit
pip install --no-build-isolation -e .
warpbit build && warpbit doctor   # auto-selects csrc/build.sh (CUDA) or csrc/build_hip.sh (ROCm/DCU)
```

```bash
# Run Nemotron-Cascade-3-30B-A3B (12 GB T2.5 or 24 GB H4) with 52L Graph (zero mamba-ssm!)
python examples/run_nemotron_cascade_30b.py \
    --repo Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5 \
    --prompt "Solve step by step: If a train travels 180 km in 2.5 hours, what is its speed in m/s?"

# List all 31 checkpoints, inspect hardware recommendations (JSON-ready for Agents), & pull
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

Full 31-checkpoint catalog (including nominal + effective bitrates, Nemotron-30B-A3B v0.9, and all 16 video/image DiT models): **[`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md)**.

| Model | Effective Bitrate | GPU Weights | Verified Result | Links |
| :--- | :---: | :---: | :--- | :---: |
| **Nemotron-Cascade-3-30B-A3B** (v0.9 T2.5 / H4) | 2.50 / 4.125 b/w + 0G Cone-Q4 Emb | 10.61 / 17.37 GiB | Single L4 52L Graph (zero `mamba-ssm`): **114.45 / 58.33 tok/s**, 20/20 parity, WT2 12.02 / **9.26** | [T2.5 HF](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-H4) |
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
| **NVIDIA Turing / Ampere / Ada / Hopper / Blackwell** (`sm_75`–`sm_120`) | Yes (`build.sh`) | Optional | RTX 3060 / 4090 / 5070 / 5090 / L4 / A100 / PRO 6000 96G (Nemotron-30B **114.5 tok/s** on L4; H4 1,466 GB/s) |
| **AMD RDNA 3 / RDNA 4 / CDNA** (`gfx1100`–`gfx942`) | Yes (`build_hip.sh`) | Optional | RX 7900 XTX / W7900D 48G (125B 38.6 tok/s) / RX 9070 XT (1.90x vs rocBLAS) / full 7 HIP libs incl. `libwarpbit_nemotron.so` |
| **Hygon DCU BW** (`gfx926`, `gfx928`, `gfx936`, Wave64) | Yes (`build_hip.sh`) | Yes (v4 LDS + Trillion Cluster) | Single 8-card node: 2x763B (1.526T) 212.7 tok/s; 4x328B (1.312T) 247.2 tok/s |
| **Ascend 910B2 · MetaX · Iluvatar · Moore Threads · Enflame** | PyTorch EP ref. | Yes (Native Backends + Tail-Biting SC16) | Identical Qwen3-8B H4 weights across 4 silicon stacks: WT2 PPL 12.9635–12.9665 (Δ < 0.003); WAVA-3 SC16 `+1.398 dB` |

---

## Documentation & Raw Telemetry

- **Architecture & Methods**: [`docs/ARCHITECTURE_V6.md`](docs/ARCHITECTURE_V6.md) · [`docs/MULTI_GPU_EP.md`](docs/MULTI_GPU_EP.md) · [`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md)
- **Raw Verification Logs**: [`results/README.md`](results/README.md) (`results/v0.6/` & `results/v0.7/` unmodified JSON logs)
- **Sister Project**: [`Lishu-Technologies/WarpVec`](https://github.com/Lishu-Technologies/WarpVec) (zero-codebook `__popc` vector compression)

---

## Licensing & Commercial Tiers

- **Community / Open-Source (Free under [GNU AGPL-3.0-or-later](LICENSE))**: Personal use, academic research, reproducible benchmarking, and open-source integration across NVIDIA CUDA, AMD ROCm/HIP, and Hygon HIP reference kernels.
- **Commercial / Enterprise ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md))**: Required for **closed-source commercial products**, **paid/hosted inference API services** without AGPL-3.0 disclosure, **6 domestic AI accelerator native backends & trillion-parameter clusters**, the private zero-external-data quantizer factory, and the hardened binary WarpBit Vault SDK (the OSS `warpbit/vault_v2.py` provides `scrypt` + `HKDF-SHA256` + chunked `ChaCha20-Poly1305` `.wbv2` AEAD + key-by-value `Rand-Sign H_128` for reproducible research & AGPL deployments).
- **Upstream Model Licenses**: Pre-quantized derivative checkpoints remain governed by their respective upstream base-model licenses (see [`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md#4-upstream-model-licenses--methodological-notes)).
- **Contact (7-day PoC / licensing)**: [founder@lishudijun.com](mailto:founder@lishudijun.com) · WeChat: `MG31t96` · Portal: [github.lishudijun.com](https://github.lishudijun.com)
