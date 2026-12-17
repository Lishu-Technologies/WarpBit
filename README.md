<div align="center">

# ⚡ WarpBit v0.6 / v0.7

**100% Native Zero-Distillation Register-Level CUDA, AMD ROCm/HIP & Triton Kernels for LLMs (vLLM), Multi-GPU `DP × EP` MoE + MTP, & Flagship Image/Video DiTs (Diffusers / ComfyUI)**

*Data-Free v0.6 / v0.7 Checkpoints (No Calibration Set or KL Distillation; Quantizer Closed-Source) · 384-Byte Keyed Gauge Vault · Open-Source Consumer CUDA / AMD ROCm HIP + Commercial 6-Domestic-Accelerator Cluster Edition*

*Run **Qwen4-35B-A3B (56.8B Total, 256E 1-Bit / 1.5-Bit)** up to **`60.27 tok/s` Native MTP** (`9.90` WT2-16k PPL in `8.84 GiB` T1.5, or `6.92 GiB` 1Bit **co-resident with `920K` Tier-1 GPU / `1M–10M+` Tiered Infinite Context**), **Gemma-4-31B-it (256S Dual-Pipe)** at **`18.15 tok/s`** (`9.63 GiB`), **Qwen3.8-27B (256S Dual-Pipe)** at **`22.42 tok/s`** (`8.13` WT2-16k PPL), **Qwen3.5-9B-H4** up to **`415.67 tok/s`**, **FLUX.2-dev (32.2B)** in **`8.97 GiB`** (`11.35 s/pass`), **MiniMax-H3-Image (33.1B)** in **`9.45 GiB`** (`13.25 s/pass`), **LTX-2.5-22B Audio+Video** in **`6.48 GiB`** (`4.32 s/pass`), and **Wan2.2-I2V-A14B** in **`4.56 GiB/expert`** — all **zero-offload on consumer NVIDIA RTX 30/40/50 & AMD RDNA 3/4 GPUs**.*

[![License](https://img.shields.io/badge/License-AGPL_3.0%2B_%2F_Commercial-blue.svg)](LICENSE)
[![Enterprise Demo](https://img.shields.io/badge/Enterprise_Demo-Living_OS_Showcase-00C896.svg)](https://github.lishudijun.com/demo/#warpbit)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173684.svg)](https://doi.org/10.5281/zenodo.25173684)
[![CUDA & ROCm](https://img.shields.io/badge/CUDA_%2B_ROCm%2FHIP-12.x%2F13.x_%7C_ROCm_6.4%2B%2F7.x-76B900.svg)](#installation--quick-start)
[![Verified GPUs](https://img.shields.io/badge/Verified_7_Targets-NVIDIA_Ampere%2FAda%2FBlackwell_%2B_AMD_RDNA3%2F4_%2B_Hygon_DCU-2ea44f.svg)](#verified-gpu-architecture-compatibility)
[![Triton](https://img.shields.io/badge/Triton-3.x_Fused_GDN_%26_SageAttn-00A8E8.svg)](#warpbit-dit-full-turbo-video--flagship-image-generation)
[![vLLM](https://img.shields.io/badge/vLLM-0.30%2B-orange.svg)](#installation--quick-start)

[**v0.6 Architecture**](docs/ARCHITECTURE_V6.md) | [**Multi-GPU `DP × EP` (v0.7)**](docs/MULTI_GPU_EP.md) | [**Three Hardware-Matched Aces**](#the-three-aces--verified-rtx-3060-12-gb-scoreboard) | [**WarpInf-F2 Tiered Context (1M–10M+)**](#warpinf-f2--hardware-adaptive-384b-vault-tiered-infinite-context-all-3-aces) | [**DiT Full-Turbo**](#warpbit-dit-full-turbo-video--flagship-image-generation) | [**Pre-Quantized Models (29 Checkpoints)**](#pre-quantized-v06--v07-checkpoints-24-consumer--5-hbm--cluster-flagships) | [**7-Platform Verification**](#multi-gpu-dp--ep-open-source-consumer-cudahip--7-platform-cross-architecture-verification) | [**Raw Telemetry JSONs**](results/v0.7/README.md) | [**Commercial Licensing**](COMMERCIAL_LICENSE.md)

<br>

<img src="docs/assets/warpbit_benchmark_en.png" alt="WarpBit Verified RTX 3060 12 GB Benchmark Overview" width="100%" />

</div>

---

## Why WarpBit v0.6?

Standard quantization stacks (AWQ, GPTQ, GGUF, BitsAndBytes) leave embeddings/heads uncompressed, depend on calibration sets or post-hoc teacher-student KL distillation, and lose half of GeForce consumer Tensor Core throughput to FP32-accumulated BF16 GEMMs and unfused 3D attention.

**WarpBit v0.6** is a **Cross-Platform (NVIDIA CUDA + AMD ROCm/HIP + Hygon DCU) Data-Free QTIP-Style TCQ & H4 Register-Level Inference System** built across **Three Hardware-Matched Aces** (*note: v0.6 checkpoints are generated data-free without calibration sets or KL distillation by our closed-source quantizer factory; legacy v0.2 `H4-GPTQ`/`T2.5-LDLQ` reference artifacts remain in `benchmarks/` and `docs/` for historical comparison. For TCQ tracks, payload bitrates `1.00 / 1.50 / 2.00 b/w` carry `0.25 b/w` per-128-group side-info [`s0` int16 + `sc` fp16], i.e., **`1.25 / 1.75 / 2.25 b/w` effective**; `H4` is `4.00 b/w` payload + `0.125 b/w` scale = `4.125 b/w` effective*):

1. **Ace 1 — `WarpBit-H4` (`4.125 b/w`, `F2-Chirp` + Zero-LUT `lop3.b32` Tensor Core, `csrc/h4_kernels.cu`)**
   - Compresses **100% of linear projections + `embed_tokens` + `lm_head`**.
   - Zero-SMEM Register-Only `F2-Chirp` (`H_128 D_F2 H_128`) disperses activation/weight outliers in `~3.5 µs`.
   - Serves **`Qwen3.5-9B-WarpBit-H4`** in **`4.30 GiB`** up to **`415.67 tok/s`** (`1K B=16`), **`383.66 tok/s`** (`1K B=8`; reference legacy v0.2 AWQ-Marlin run `342.34` in `benchmarks/results/res_awq_marlin_1k.json`, separate runs), and **`79,133` 4K KV tokens (`18.45×` concurrency)** on a single RTX 3060 12 GB.

2. **Ace 2 — `WarpBit-256S-Native` (`2.00 / 2.50 b/w`, 384B-Keyed 256-State Dual-Pipeline, `csrc/f2_256s_dualpipe.cu`)**
   - Native v0.6 successor to legacy `T2.5` using the **384-Byte Keyed Gauge Vault** (keyed codebook obfuscation in OSS runtime; `wrong_key_cos = +0.013`).
   - 4-thread-per-group parallelism (`__shfl_up_sync`, 16 steps instead of 64) saturates **SMEM LSU (62.5%) || INT32 ALU (37.5%)** simultaneously:
     - **`2.00-bit` (`16 KB SMEM`, aligned 4-bit nibbles)**: `11.05 dB` SQNR, **`32.52 ms`** (`187.7 GB/s`) across 64L 27B.
     - **`2.50-bit` (`32 KB SMEM`, 5-bit symbols)**: **`13.96 dB`** SQNR (`92.8%` Shannon bound), **`33.40 ms`** (**`225.8 GB/s`**, `mlp.down` **`234.2 GB/s`**) — delivering `20.85–22.42 tok/s` live vLLM decode (within ~10% of unkeyed legacy v0.2 `T2.5` `~24.5 tok/s`) with keyed codebook binding.

3. **Ace 3 — `WarpBit-1024S` (`1.00 / 1.50 / 2.00 b/w` payload = `1.25 / 1.75 / 2.25 b/w` effective, `csrc/f2_fastreg_v3.cu`) + Sub-2-Bit 256E MoE + Native MTP Speculative Decoding**
   - **`64 KB SMEM` `v5` GEMV**, **`5.17×` faster SMEM DiT Unpack**, and **100%-Active-Warp 1-Launch 3D MoE `v5`** (40 layers of 256E MoE MLP in **`6.60 ms/tok`**).
   - Pairs with our **Triton Register-Resident Fused GDN Kernel** (`tests/triton_fused_gdn.py`), **`QD=16 POSIX_FADV_RANDOM` Zero-VRAM 4-bit CPU PLE**, and **Zero-Recompute `CUDA Graph` Native Qwen4 MTP** to drive **`Qwen4-35B-A3B-WarpBit-1Bit` (56.8B total)** in **`6.92 GiB` VRAM** at **`40.0 tok/s` (`B=1`)** and up to **`58.87 tok/s`** (`MTP K=3`, greedy-equivalent to quantized `B=1` on 2/3 prompts; rare 1-ULP ties possible from split-K `atomicAdd`) on RTX 3060 12 GB.

4. **★ `WarpInf-F2` — Hardware-Adaptive 384B-Vault Tiered Infinite Context (`csrc/warpinf_f2_kv.cu` + `warpbit/v6/infinite_ctx.py`)**
   - **Unified across ALL 3 Aces (`H4` | `256S Dual-Pipeline` | `1024S MoE`)**: Automatically probes remaining GPU VRAM after loading any model and partitions KV across **Tier-0** (lossless BF16 sinks + local window), **Tier-1** (bounded GPU-resident `7.11×`-compressed 2-bit / `3.76×` 4-bit `F2-Chirp` Max-Lloyd KV pool), and **Tier-2** (Zero-VRAM Pinned-RAM + `POSIX_FADV_RANDOM` `QD=16 os.pread` NVMe spillover → **`1M → 10M+` context under bounded Tier-1 GPU KV pool + lightweight `O(N/page)` metadata index**).
   - **Involutory Coupling & Quest-Style Page Routing**: Exploits `F2-Chirp` involutory orthogonality ($R^T = R, R^2 = I$) so $(Q R)(K R)^T = Q K^T$ and $\text{Attn} = (\text{softmax}(Q_{\text{rot}} K_{\text{rot}}^T / \sqrt{d})\, V_{\text{rot}})\, R$ — KV is compressed ONCE in rotated space, bound with the **384B Keyed Vault** (`mismatched_passphrase_cos = 0.0020`), scanned at **1,048,576 synthetic single-layer tokens in `0.506 ms`** via exact **Quest-style** per-channel min/max box upper bounds (Tang et al., ICML 2024; strict `alpha=1.0` default in v2, [raw telemetry](results/v0.6/verify_warpinf_f2_infinite.json)), and decoded in GPU registers with zero FP16 KV materialization.

5. **★ Experimental v0.6 Extensions (`warpbit.v6`)** ([Full Architecture](docs/ARCHITECTURE_V6.md))
   - **`Polyglot` Single-Bitstream Dual-Brain (`csrc/polyglot_f2_kernels.cu`)**: Two independent matrices in ONE `2.00 b/w` bitstream (`~34 µs` key swap, verified live in `tests/verify_warpbit_v6.py`).
   - **Zero-Requantization Anti-Collusion Watermark (`warpbit.v6.watermark`)**: Scale-domain spread-spectrum watermark (`4.65 ms/client`, 3-client averaging collusion + 2% wash noise tested in `tests/verify_warpbit_v6.py`).
   - **Living Brain Sidecar (`warpbit.v6.living_sidecar`)**: Prototype `CA3+CA1` 1-bit signature episodic memory + `FirstPersonMind` gate (packed 1-bit index is `128 B/fact`; prototype Python class also caches FP32 debug vectors in RAM for hot-edit inspection).
   - **Next-Gen `O(L)` Symplectic-Wave-Delta SSM (`warpbit.v6.symplectic_ssm`)**: Overflow-free Triton kernel (`triton_symplectic_kernel.py`).

---

## The Three Aces — Verified RTX 3060 12 GB Scoreboard

*All measurements taken on a single consumer **NVIDIA RTX 3060 12 GB (`sm_86`)**, WSL2 Ubuntu-24.04, CUDA 13.0, PyTorch 2.14.0+cu130, vLLM 0.34.0. **Zero calibration data & zero post-hoc KL distillation** across all v0.6 models.*

### 1. Ace 1 — `WarpBit-H4` High-Concurrency Throughput & Official Accuracy (`Qwen3.5-9B-WarpBit-H4`, `4.30 GiB`)

| Context | `B=1` | `B=2` | `B=4` | `B=8` | `B=16` | KV Concurrency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ctx = 1024`** | **`67.77 tok/s`** (`14.8 ms`) | **`128.39 tok/s`** | **`226.00 tok/s`** | **`383.66 tok/s`** *(vs AWQ-Marlin `342.3`)* | **`415.67 tok/s`** *(`26.0/req`)* | **`33.5×`** |
| **`ctx = 4096`** | **`66.18 tok/s`** (`15.1 ms`) | **`117.29 tok/s`** | **`207.37 tok/s`** | **`269.77 tok/s`** *(`33.7/req`)* | — | **`79,133` KV tok (`18.45×`)** |

| Quick Regression Eval (Fast Sanity Subsets, Not Full `lm-eval`) | `Qwen3.5-9B-WarpBit-H4` (`4.30 GiB`) | `Qwen3.8-27B-WarpBit-v6` (`8.14 GiB`, 2.50b 256S Dual-Pipe) |
| :--- | :---: | :---: |
| **WikiText-2 PPL** *(non-standard `32×511 = 16,352` tok, `ctx=512`)* | **`9.6035`** | **`8.1289`** *(-1.72 PPL vs 2.00b)* |
| **ARC-Challenge** *(first `n=50`, wide CI)* | **`96.0%`** (48/50) | **`98.0%`** (49/50) |
| **ARC-Easy** *(first `n=50`, wide CI)* | **`98.0%`** (49/50) | **`98.0%`** (49/50) |
| **BoolQ** *(first `n=50`, wide CI)* | **`92.0%`** (46/50) | **`92.0%`** (46/50) |
| **GSM8K** *(first `n=25`, wide CI)* | **`92.0%`** (23/25) | **`80.0%`** (20/25) |
| **Python Exec `pass@1`** *(`n=10` sanity tasks)* | **`90.0%`** (9/10) | **`100.0%`** (10/10) |
| **Live vLLM `B=1` Speed** | **`67.77 tok/s`** | **`20.85 – 22.42 tok/s`** *(256S Dual-Pipe + CUDA Graphs)* |

> *Statistical note: Small-sample sanity checks (`n=10–50`) have wide 95% confidence intervals and `16,352`-token `ctx=512` WikiText-2 PPL is not directly comparable to full-test-set `ctx=2048` literature PPL. All raw v0.6 hardware JSON telemetry committed in [`results/v0.6/`](results/v0.6/README.md).*

### 2. Ace 2 — `WarpBit-256S-Native` 384B-Keyed Dual-Pipeline (`csrc/f2_256s_dualpipe.cu`)

| Track (100% Native + 384B Key Vault) | SMEM Footprint | Zero-Distill SQNR | 64L 27B Total GEMV | Effective Bandwidth | Wrong-Key Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2.00-bit` (12-bit De Bruijn)** | **`16 KB`** *(aligned 4-bit)* | **`11.05 dB`** | **`32.52 ms`** | **`187.7 GB/s`** | `+0.0134` (Locked) |
| **`2.50-bit` (13-bit De Bruijn)** | **`32 KB`** *(5-bit symbol)* | **`13.96 dB`** *(92.8% Shannon)* | **`33.40 ms`** | **`225.8 GB/s`** *(`mlp.down` `234.2`)* | `+0.0134` (Locked) |

### 3. Ace 3 — `Qwen4-35B-A3B-WarpBit-1Bit` (56.8B Total / 256E 1-Bit) + Native MTP Speculative Decoding

*Resident GPU VRAM: **`6.92 GiB`** · Peak VRAM: **`7.39 GiB`** · WikiText-2 PPL (`16,352` tok, `ctx=512`): **`15.8239`** · Zero-VRAM 4-bit CPU PLE (`QD=16 POSIX_FADV_RANDOM`) · 40L 256E MoE MLP = **`6.60 ms/tok`** · Triton Fused GDN + Full CUDA Graph. Parity is measured against the quantized `B=1` greedy baseline (not BF16); split-K `atomicAdd` float reduction can produce rare 1-ULP ties.*

| Task Prompt *(96 tok, single run)* | Eager `B=1` | CUDA-Graph `B=1` | Native MTP Peak | Accept Rate / `tau` | Parity vs Quantized `B=1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Chinese Physics** *(Newton's Laws)* | `8.39 tok/s` | **`39.97 tok/s`** (`4.76×`) | **`44.51 tok/s`** (`K=1`) | `74.5%` / `1.75 tok/step` | **`exact = True`** |
| **English Tech** *(GPU Bank Conflicts)* | `~8.4 tok/s` | **`40.00 tok/s`** (`4.76×`) | **`43.39 tok/s`** (`K=2`) | `57.8%` / `2.16 tok/step` | *(1-ULP tie)* |
| **Python Code** *(QuickSort)* | `6.70 tok/s` | **`39.44 tok/s`** (`5.89×`) | **`58.87 tok/s`** (`K=3`) | **`81.0%`** / **`3.43 tok/step`** | **`exact = True`** *(`K=2/3/4`)* |

---

## ∞ `WarpInf-F2` — Hardware-Adaptive 384B-Vault Tiered Infinite Context (All 3 Aces)

Every consumer GPU has a different remaining VRAM budget after loading model weights (`1 GiB` on an 8 GB card vs. `3–6.5 GiB` on a 12 GB RTX 3060 vs. `14+ GiB` on a 24 GB card). **`WarpInf-F2`** (`csrc/warpinf_f2_kv.cu` → `libwarpbit_infkv.so`, `warpbit/v6/infinite_ctx.py`) works uniformly across **`H4`**, **`256S Dual-Pipeline`**, and **`1024S MoE`** with a **bounded Tier-1 GPU KV pool** (plus an `O(N/page)` metadata index):

- **Live 56.8B `Qwen4-35B-A3B-WarpBit-1Bit` Verification (`tests/verify_warpinf_qwen4_live.py`, Single RTX 3060 12 GB)**:
  - **2-bit `WarpInf-F2` (`7.11×` shrink)**: **`0.98616` logit cosine** vs. exact BF16 KV; exact recovery of buried passcode `WARPBIT-ALPHA-94827` from Vault-keyed compressed pages.
  - **4-bit `WarpInf-F2` (`3.76×` shrink)**: **`0.99362` logit cosine** vs. exact BF16 KV.
  - **Co-Resident Auto-VRAM Pre-Allocation**: Alongside the **`6.92 GiB`** 56.8B Qwen4 weights on ONE 12 GB RTX 3060 (`3.79 GiB` free minus `1.0 GiB` safety reserve = `2.79 GiB` budget), `WarpInf-F2` pre-allocates Tier-1 capacity for **`920,384` tokens** (`Peak VRAM = 9.50 GiB / 12.00 GiB`) + **Tier-2 NVMe `os.pread` spillover (`1M → 10M+`)**.
- **Synthetic Single-Layer `1,048,576`-Token (1M) NIAH & Keyed Binding Benchmark (`tests/verify_warpinf_f2_infinite.py`, [raw JSON](results/v0.6/verify_warpinf_f2_infinite.json), RTX 3060 12 GB)**:
  - **1M-Token Synthetic NIAH Recall (`5% / 25% / 50% / 75% / 95%`, strict `alpha=1.0` default in v2)**: **`5 / 5` (`100%`)**, **1M single-layer GPU Cauchy-Envelope scan = `0.506 ms`**, E2E 1M single-layer cross-tier decode = **`3.58 ms`**, peak 1-layer VRAM = **`161.1 MiB`**, **NVMe `os.pread` Tier-2 recall = `0.93709` (`3.10 ms`)**, with **hot/cold tier-invariant determinism** (`max_abs_diff = 0.0` at fixed `top_k`).
  - **384B Keyed Vault Obfuscation**: Matching passphrase **`0.88880`** vs. mismatched passphrase (`vault-2026` vs `vault-2027`) **`0.00203`**.

| WarpBit v0.6 Ace Track (RTX 3060 12 GB / 8 GB) | `V_budget` Basis | FP16 KV @ 1M | `WarpInf-F2` 2-Bit @ 1M | Tier-1 GPU Capacity | Tier-2 Extension |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ace 1 — `H4` (`Qwen3.5-9B`, `4.30 GiB`)** | `6.50 GiB` explicit budget | `32.0 GiB` (OOM) | **`4.50 GiB`** | **`1,390,976` tokens** | Pinned-RAM / NVMe `os.pread` (`10M+`) |
| **Ace 2 — `256S Dual-Pipe` (`Qwen3.8-27B`, `8.14 GiB`)** | `2.80 GiB` explicit budget | `64.0 GiB` (OOM) | **`9.00 GiB`** | **`240,640` tokens** | Pinned-RAM / NVMe `os.pread` (`1M–10M+`) |
| **Ace 3 — `1024S MoE` (`Qwen4-35B-A3B`, `6.92 GiB`)** | `2.79 GiB` auto (`3.79 - 1.0` reserve) | `20.0 GiB` (OOM) | **`2.81 GiB`** | **`920,384` tokens** *(pre-alloc live)* | Pinned-RAM / NVMe `os.pread` (`1M–10M+`) |
| **Tight 8 GB Consumer GPU** | `1.00 GiB` explicit budget | `20.0 GiB` (OOM) | **`2.81 GiB`** | **`277,184` tokens** | Pinned-RAM / NVMe `os.pread` (`1M–10M+`) |

```python
from warpbit.v6 import WarpInfF2Engine

# Auto-detects remaining VRAM on ANY 8/12/16/24 GB GPU across H4, 256S Dual-Pipe, or 1024S MoE!
inf_ctx = WarpInfF2Engine.for_warpbit_model(
    ace_track="1024s", n_attn_layers=10, h_q=16, h_kv=2, head_dim=256,
    bits_mode=2, tier2_mode="nvme_pread",  # 7.11x shrink + O(1)-VRAM NVMe infinite spillover
)
```

---

## 🎬 WarpBit-DiT Full-Turbo: Video & Flagship Image Generation (8–12 GB GPUs)

WarpBit v0.6 introduces **WarpBit-DiT Full-Turbo** (`warpbit/dit/linear.py` + zero-dependency pure-Triton `warpbit/dit/sage_attn.py`):
- **GeForce Full-Rate `FP16-acc` Safe-Guard (`set_dit_fast_fp16_acc(True)`)**: Unlocks full-rate `40.6 TFLOPS` FP16-accumulate Tensor Cores on consumer GeForce RTX 30/40/50 (vs `25.5 TFLOPS` BF16 cap) with automatic `max(|x|) ≤ 8.0` dynamic-range rescaling so deep MMDiT spikes never overflow `NaN`.
- **Zero-Dependency Pure-Triton `WarpBit-SageAttention` (`warpbit_sage_sdpa_context`)**: INT8-QK + FP16-acc-PV 3D Attention with key-smoothing & 1D key-padding mask support — **`1.57×–1.74×` faster** than PyTorch SDPA with **`0.99991` cosine similarity** and zero external C++ installs.
- **Input-Aware `F2-Chirp` Q/K/V Rotation Cache + cuBLASLt Fused Bias Epilogue + `5.17×` Faster SMEM Unpack**.

### Verified Single RTX 3060 12 GB DiT Full-Turbo Matrix (`v0.6 F2-X10`, Zero CPU Offload!)

| Model & Resolution | Original BF16 | GPU Weights (`F2-X10`) | Peak VRAM | Full-Turbo Latency | Speedup vs Legacy | Cosine vs BF16 (0 NaN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen-Image-2512`** *(20B, `1024×1024`)* | `38.06 GiB` | **`6.40 GiB`** | **`7.00 GiB`** *(8G Ready!)* | **`4.45 s/pass`** *(CFG **`~8.90 s/step`**)* | **`1.35×`** vs v0.2 (`12.05s`) | **`0.999961`** *(PSNR `+2.31 dB` vs v0.2)* |
| **`HunyuanVideo-13B`** *(13B, `768×448×33f`)* | `25.64 GiB` | **`4.94 GiB`** | **`7.11 GiB`** *(8G Ready!)* | **`15.31 s/step`** | **`3.26×`** vs v0.2 (`49.94s`) | **`0.999913`** *(vs H4 `0.9944`)* |
| **`Wan2.2-T2V-A14B`** *(27B MoE, `832×480×33f`)* | `53.20 GiB` | **`4.57 GiB/exp`** | **`8.11 GiB`** | **`26.87 s/pass`** | **`2.56×`** vs H4 (`68.69s`) | **`0.999851`** *(vs H4 `0.9840`)* |
| **`Wan2.2-I2V-A14B`** *(27B MoE I2V, `832×480×33f`)* | `57.00 GiB` | **`4.56 GiB/exp`** | **`8.11 GiB`** | **`25.67 s/pass`** | **`1.10×`** vs BF16-Opt (`80/80` Sage) | **`0.999866`** / **`0.999919`** |
| **`LTX-2-19B`** *(19B Audio+Video, `768×512×49f`)* | `37.76 GiB` | **`6.22 GiB`** | **`6.86 GiB`** *(8G Ready!)* | **`4.30 s/pass`** | **`3.37×`** vs v0.2 (`~14.5s`) | Vid **`0.999858`** / Aud **`0.999937`** |
| **`LTX-2.5-22B`** *(22B Audio+Video, `768×512×49f`)* | `39.13 GiB` | **`6.48 GiB`** | **`7.16 GiB`** *(8G Ready!)* | **`4.32 s/pass`** | **`1.10×`** vs BF16-Opt (`5.53×` shrink) | Aud **`0.999941`** *(0 NaN)* |
| **`MiniMax-H3-Image`** *(33.1B 6-Step PDD, `1024×1024`)* | `61.74 GiB` | **`9.54 GiB`** | **`10.58 GiB`** *(12G Fit!)* | **`13.25 s/pass`** *(`~79.5s` 6-step)* | **`6.53×` shrink** (`99.75%` quant) | **`0.999834`** *(0 NaN)* |
| **`FLUX.2-dev`** *(32.2B Flagship, `1024×1024`)* | `60.02 GiB` | **`8.97 GiB`** | **`10.77 GiB`** *(12G Fit!)* | **`11.35 s/pass`** *(`1.19×` vs BF16-SDPA)* | **`6.69×` shrink** (`56/56` Sage) | **`0.999481`** *(0 NaN)* |

### Verified Single RTX 4090 24 GB Flagship `H4-Chirp` Matrix (`4.125 b/w`, Zero CPU Offload!)

| Model & Resolution (Live RTX 4090 `sm_89`) | Original BF16 | GPU Weights (`H4`) | Peak VRAM | BF16-SDPA / Full-Turbo | Cosine vs BF16 (`0 NaN`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FLUX.2-dev-WarpBit-H4`** *(32.2B, `1024×1024`)* | `60.02 GiB` | **`15.71 GiB`** | **`17.62 GiB`** | **`2.28 s/pass`** / `2.47 s/pass` | **`0.999784`** (`56/56` Sage) |
| **`MiniMax-H3-Image-WarpBit-H4`** *(33.1B, `1024×1024`)* | `61.74 GiB` | **`16.06 GiB`** | **`17.12 GiB`** | **`0.79 s/pass`** *(6-step `~4.7s`!)* / `0.92 s/pass` | **`0.999806`** (`50/52` Sage) |
| **`LTX-2.5-22B-WarpBit-H4`** *(22B A+V, `768×512×49f`)* | `39.13 GiB` | **`9.77 GiB`** | **`10.40 GiB`** | **`0.91 s/pass`** / `1.06 s/pass` | Vid **`0.996451`** / Aud **`0.999943`** |
| **`Wan2.2-I2V-A14B-WarpBit-H4`** *(27B Dual-14B, `832×480×33f`)* | `57.00 GiB` | **`7.26 GiB/exp`** | **`10.79 GiB`** | `5.84 s/pass` / **`5.36 s/pass`** | **`0.999833`** / **`0.999903`** (`80/80` Sage) |

```python
from warpbit.dit import load_warpbit_dit_into_module, set_dit_fast_fp16_acc, warpbit_sage_sdpa_context

set_dit_fast_fp16_acc(True)  # GeForce 40.6 TFLOPS FP16-acc with max(|x|)<=8.0 spike guard
with warpbit_sage_sdpa_context(enabled=True):  # Pure-Triton INT8-QK + FP16acc-PV 3D Attention
    out = transformer(...)
```

---

## Pre-Quantized v0.6 / v0.7 Checkpoints (24 Consumer + 5 HBM & Cluster Flagships)

### A. Consumer-GPU Checkpoints (24 Models · 8–24 GB VRAM)

All 24 consumer checkpoints are **100% Data-Free, Zero-Distillation WarpBit v0.6** builds mirrored on **HuggingFace (`Jugan1996`)** and **ModelScope (`jugan96`)**:

| Model | Track / Format | GPU VRAM | Verified Live GPU Result (RTX 3060 12G / RTX 4090 24G) | HuggingFace | ModelScope |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **`Qwen3.5-9B-WarpBit-H4`** | `4.125b` H4-Chirp | `4.30 GiB` | `415.67 tok/s` (`B=16`) · WT2 PPL `9.60` · `96%` ARC-C | [HF](https://huggingface.co/Jugan1996/Qwen3.5-9B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/Qwen3.5-9B-WarpBit-H4) |
| **`Qwen3.8-27B-WarpBit-v6`** | `2.50b` 256S Dual-Pipe | `8.14 GiB` | **`22.42 tok/s`** · WT2 PPL **`8.13`** · **`100%` Code pass@1** | [HF](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) | [MS](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) |
| **`Gemma-4-31B-it-WarpBit-v6`** | `2.50b` 256S Dual-Pipe | **`9.63 GiB`** | **`18.15 tok/s`** · **`100%` ARC-E · `96%` GSM8K · `90%` Code** | [HF](https://huggingface.co/Jugan1996/Gemma-4-31B-it-WarpBit-v6) | [MS](https://modelscope.cn/models/jugan96/Gemma-4-31B-it-WarpBit-v6) |
| **`Qwen4-35B-A3B-WarpBit-1Bit`** | `1.00b` 256E MoE + MTP | `6.92 GiB` | `40.0 tok/s` B=1 · **`58.87 tok/s` Lossless MTP** · PPL `15.82` | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-1Bit) | [MS](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-1Bit) |
| **`Qwen4-35B-A3B-WarpBit-T1.5`** | `1.50b` 256E MoE + MTP | **`8.84 GiB`** | `37.0 tok/s` B=1 · **`60.27 tok/s` Lossless MTP** · **WT2 PPL `9.90`** | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-T1.5) | [MS](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-T1.5) |
| **`Qwen3-Omni-30B-A3B-WarpBit-T1.5`** | 4-Tier Acoustic-Safe MoE | `9.36 GiB` | `23.04 tok/s` · WT2 PPL **`12.99`** · **`0.00% CER`** CN Voice | [HF](https://huggingface.co/Jugan1996/Qwen3-Omni-30B-A3B-WarpBit-T1.5) | [MS](https://modelscope.cn/models/jugan96/Qwen3-Omni-30B-A3B-WarpBit-T1.5) |
| **`Qwen3-Coder-30B-A3B-WarpBit-T1.5`** | `1.50b` 128E Coder MoE | **`6.66 GiB`** | **`90.0%` Python `pass@1`** (`9/10`) · `19.84 tok/s` · **`8.53×` shrink** (8G GPU!) | [HF](https://huggingface.co/Jugan1996/Qwen3-Coder-30B-A3B-WarpBit-T1.5) | [MS](https://modelscope.cn/models/jugan96/Qwen3-Coder-30B-A3B-WarpBit-T1.5) |
| **`GLM-4.7-Flash-WarpBit-T1.5`** | `1.50b` 64E MLA+MoE | **`7.02 GiB`** | **`80.0%` Python `pass@1`** (`8/10`) · `14.38 tok/s` · **`7.93×` shrink** (8G GPU!) | [HF](https://huggingface.co/Jugan1996/GLM-4.7-Flash-WarpBit-T1.5) | [MS](https://modelscope.cn/models/jugan96/GLM-4.7-Flash-WarpBit-T1.5) |
| **`FLUX.2-dev-WarpBit-H4`** | `4.125b` H4-Chirp (24G) | `15.71 GiB` | **RTX 4090 `2.28 s/pass`** (`17.62G` peak, `cos 0.99978`, `3.82×` shrink) | [HF](https://huggingface.co/Jugan1996/FLUX.2-dev-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/FLUX.2-dev-WarpBit-H4) |
| **`FLUX.2-dev-WarpBit-T2.5`** | `v6 F2-X10` (12G Fit!) | **`8.97 GiB`** | **RTX 3060 `11.35 s/pass`** (`10.77G` peak, `56/56` Sage, **`6.69×` shrink**!) | [HF](https://huggingface.co/Jugan1996/FLUX.2-dev-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/FLUX.2-dev-WarpBit-T2.5) |
| **`Qwen-Image-2512-WarpBit-H4`** | `4.125b` H4-Chirp | `10.08 GiB` | `10.85 s/step` (`1024×1024`, crisp calligraphy) | [HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/Qwen-Image-2512-WarpBit-H4) |
| **`Qwen-Image-2512-WarpBit-T2.5`** | `v6 F2-X10` (8G Ready) | **`6.40 GiB`** | **`4.45 s/pass`** (`7.00G` peak, `cos 0.99996`) | [HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/Qwen-Image-2512-WarpBit-T2.5) |
| **`MiniMax-H3-Image-WarpBit-H4`** | `4.125b` H4-Chirp (24G) | `16.06 GiB` | **RTX 4090 `0.79 s/pass`** (6-step `~4.7s`! `17.12G` peak, `cos 0.99981`) | [HF](https://huggingface.co/Jugan1996/MiniMax-H3-Image-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/MiniMax-H3-Image-WarpBit-H4) |
| **`MiniMax-H3-Image-WarpBit-T2.5`** | `v6 F2-X10` (12G Fit!) | **`9.45 GiB`** | **`13.25 s/pass`** (`10.58G` peak, **`6.53×` shrink** from 61.7G!) | [HF](https://huggingface.co/Jugan1996/MiniMax-H3-Image-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/MiniMax-H3-Image-WarpBit-T2.5) |
| **`HunyuanVideo-13B-WarpBit-H4`** | `4.125b` H4-Chirp | `6.72 GiB` | `46.66 s/step` (`768×448×33f`) | [HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/HunyuanVideo-13B-WarpBit-H4) |
| **`HunyuanVideo-13B-WarpBit-T2.5`** | `v6 F2-X10` (8G Ready) | **`4.94 GiB`** | **`15.31 s/step`** (`7.11G` peak, **`3.26×`** vs v0.2) | [HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/HunyuanVideo-13B-WarpBit-T2.5) |
| **`Wan2.2-T2V-A14B-WarpBit-H4`** | `4.125b` H4-Chirp | `7.25 GiB` | `68.69 s/pass` (`832×480×33f`) | [HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/Wan2.2-T2V-A14B-WarpBit-H4) |
| **`Wan2.2-T2V-A14B-WarpBit-T2.5`** | `v6 F2-X10` | **`4.57 GiB`** | **`26.87 s/pass`** (`8.11G` peak, **`2.56×`** vs H4) | [HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/Wan2.2-T2V-A14B-WarpBit-T2.5) |
| **`Wan2.2-I2V-A14B-WarpBit-H4`** | `4.125b` H4-Chirp I2V | `7.26 GiB/exp` | **RTX 4090 `5.36 s/pass`** (`10.79G` peak, `80/80` Sage, `cos 0.99990`) | [HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-H4) |
| **`Wan2.2-I2V-A14B-WarpBit-T2.5`** | `v6 F2-X10` I2V (8G) | **`4.56 GiB/exp`** | **`25.67 s/pass`** (`8.11G` peak, `80/80` Sage, `cos 0.9999`) | [HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-T2.5) |
| **`LTX-2-19B-WarpBit-H4`** | `4.125b` H4-Chirp A+V | `9.64 GiB` | `6.62 s/pass` (`768×512×49f` Audio+Video) | [HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/LTX-2-19B-WarpBit-H4) |
| **`LTX-2-19B-WarpBit-T2.5`** | `v6 F2-X10` (8G Ready) | **`6.22 GiB`** | **`4.30 s/pass`** (`6.86G` peak, **`3.37×`** vs v0.2) | [HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/LTX-2-19B-WarpBit-T2.5) |
| **`LTX-2.5-22B-WarpBit-H4`** | `4.125b` H4-Chirp A+V | `9.77 GiB` | **RTX 4090 `0.91 s/pass`** (`10.40G` peak, Vid `0.9965` / Aud `0.99994`) | [HF](https://huggingface.co/Jugan1996/LTX-2.5-22B-WarpBit-H4) | [MS](https://modelscope.cn/models/jugan96/LTX-2.5-22B-WarpBit-H4) |
| **`LTX-2.5-22B-WarpBit-T2.5`** | `v6 F2-X10` (8G Ready) | **`6.48 GiB`** | **`4.32 s/pass`** (`7.16G` peak, **`5.53×` shrink**, 8 GB ready!) | [HF](https://huggingface.co/Jugan1996/LTX-2.5-22B-WarpBit-T2.5) | [MS](https://modelscope.cn/models/jugan96/LTX-2.5-22B-WarpBit-T2.5) |

### B. Data-Center HBM Single-Card & Multi-GPU Cluster Flagships (5 Models · 125B–763B MoE)

| Model | Track / Format | GPU HBM Weights | Verified Live Silicon Telemetry ([v0.6 JSON](results/v0.6/verify_blackwell_g4_96g_3models.json) · [v0.7 JSON](results/v0.7/verify_blackwell_g4_glm53_v7_t20.json)) | Downloads |
| :--- | :---: | :---: | :--- | :---: |
| **`Qwen3.5-122B-A10B-WarpBit-T1.5`** *(125B, 256E)* | v0.6 `1.50b` (`1.75 b/w` eff.) + `H4` | **`26.92 GiB`** *(from `233G`, `8.7×`)* | **RTX PRO 6000 Blackwell 96G (`sm_120`)**: **`105.06 tok/s`** 48L CUDA Graph (`n=5` median, `IQR=0.71`), **WT2 PPL `7.1861`** (`16,352` tok, `ctx=512`, `0` NaN), `1,466.3 GB/s` H4 LM-Head, 48L MoE `4.19 ms/tok` · **AMD W7900D 48G**: `38.61 tok/s` (`PPL 7.1762`), **DCU 64G**: `24.83 ms/tok`, **A100-40G**: `11.79 ms/tok` | [HF](https://huggingface.co/Jugan1996/Qwen3.5-122B-A10B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen3.5-122B-A10B-WarpBit-T1.5) |
| **`Qwen3.8-Flash-Next-WarpBit-T2.0`** *(185B, 512E)* | v0.6 `2.00b` (`2.25 b/w` eff.) + CPU-PLE | **`35.96 GiB`** *(+ `26.82G` C++ `mmap` PLE)* | **RTX PRO 6000 Blackwell 96G (`sm_120`)**: **`77.47 tok/s`** 46L-Tail CUDA Graph + C++ PLE (`n=5` median, `IQR=0.01`), **WT2 PPL `3.9989`** (`16,352` tok, `ctx=512`, `0` NaN), `1,447.4 GB/s` H4 LM-Head, 48L MoE `3.41 ms/tok` · **AMD W7900D 48G**: `25.64 tok/s` (`PPL 4.0141`), **DCU 64G**: `14.31 ms/tok` | [HF](https://huggingface.co/Jugan1996/Qwen3.8-Flash-Next-WarpBit-T2.0) · [MS](https://modelscope.cn/models/jugan96/Qwen3.8-Flash-Next-WarpBit-T2.0) |
| **`GLM-5.3-Flash-WarpBit-T1.5`** *(328B, 288E)* | v0.6 `1.50b` (`1.75 b/w` eff.) + `H4` | **`67.33 GiB`** *(from `306G` FP8 / `611G` BF16)* | **RTX PRO 6000 Blackwell 96G (`sm_120`, Single Card!)**: **`49.51 tok/s`** 45L CUDA Graph (`n=5` median, `IQR=0.35`, Triton mHC Sinkhorn-20 + KDA + 288E TopK), **WT2 PPL `9.1973`** (`16,352` tok, `ctx=512`, `0` NaN), `1,444.7 GB/s` H4 LM-Head, 42L 288E MoE `8.78 ms/tok`, Peak `68.93 GiB` (zero-meta audit passed) | [HF](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-T1.5) |
| **`GLM-5.3-Flash-WarpBit-v0.7-T2.0`** *(328B, 288E, ★ v0.7 Flagship)* | **v0.7 `2.00b` (`~2.006 b/w` eff.)** `Rand-Sign H_128` + `zero-s0` + `per-row sc` + `H4` | **`76.37 GiB`** *(Peak `80.57 GiB` on 96G!)* | **RTX PRO 6000 Blackwell 96G (Single Card)**: **`46.76 tok/s`** 45L CUDA Graph (`n=5` median, `IQR=0.22`), **WT2 PPL `5.4342`** (**`-40.9%` vs v0.6 T1.5**), `1,446.0 GB/s` H4 LM-Head · **8× Hygon DCU BW 64G (`DP4×EP2`, 4×328B = `1.312T`!)**: `17.87 tok/s` (`B=1`/replica), **`228.00 tok/s`** (`128u`), **`247.21 tok/s`** (`256u`, Peak `52.85 GiB/DCU`) | [HF](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-v0.7-T2.0) |
| **`DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0`** *(763B, 384E + 204B Engram, ★ v0.7 Flagship)* | **v0.7 `2.00b` (`~2.003 b/w` eff.)** `Rand-Sign H_128` + `zero-s0` + `H4` + Zero-VRAM CPU-Engram | **`134.80 GiB`** *(+ `97.28 GiB` CPU `mmap`, `0 GiB` GPU Engram)* | **8× Hygon DCU BW 64G (`EP=8`, `21.84 GiB/DCU`)**: **WT2 PPL `4.5309`** (`16,352` tok, `ctx=512`, `0` NaN), `16.89 tok/s` GPU / `15.72` E2E (`B=1`), **`114.29 tok/s`** (`B=32`, `+76.6%`), **`160.82 tok/s`** GPU / `157.87` E2E (`B=128`) · **`DP2×EP4` (2×763B = `1.526T` on 1 Node!, `36.94 GiB/DCU`)**: `15.57 tok/s` (`B=1`/replica), **`212.73 tok/s`** GPU / **`210.30 tok/s`** E2E (`128u`, `26.7 GiB` free/DCU) | [HF](https://huggingface.co/Jugan1996/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) |

---

## Verified GPU Architecture Compatibility

WarpBit v0.6 ships a **universal single-source CUDA + AMD ROCm/HIP kernel layer** (`csrc/warpbit_compat.h` + `csrc/build.sh` + `csrc/build_hip.sh`) with **zero overhead on NVIDIA CUDA** and **32-lane sub-warp portability on AMD RDNA 3/4 & CDNA/Hygon DCU**. Every major consumer NVIDIA & AMD architecture has been **live-verified on real silicon** (`6/6 v6-verify` + `1M NIAH 5/5` + native `H4-Chirp` / `256S` / `InfKV` / `ZC`):

| Architecture / Series | Target ISA | Live Silicon Verified | `F2-FastReg-v3` (1.50b 89.1M) | `WarpInf-F2` 1M NIAH | `H4-Chirp128` BF16 / Proof |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **NVIDIA RTX 30 (Ampere)** | `sm_86` | **RTX 3060 12 GB** *(CUDA 13.0)* | **`0.349 ms`** (**`1.52×`** vs BF16) | **`5/5`** · `0.506 ms` scan · `3.58 ms` E2E | ✅ `6/6` `.so` + `6/6` v6 + 20 checkpoints live |
| **NVIDIA RTX 40 (Ada)** | `sm_89` | **RTX 4090 24 GB** *(CUDA 12.8)* & **L4 24 GB** | **`0.090 ms`** (`parity 8.34e-7`) | **`5/5`** · **`0.076 ms`** scan · `2.37 ms` E2E | ✅ `6/6` `.so` + `6/6` v6 + all 4 big 24G `H4` live |
| **NVIDIA RTX 50 / PRO (Blackwell)** | `sm_120` | **RTX 5070 12 GB** & **RTX PRO 6000 96 GB** *(CUDA 13.0)* | **`125B 105.06 tok/s`** · **`185B 77.47 tok/s`** · **`328B T1.5 49.51` / `v0.7 T2.0 46.76 tok/s (PPL 5.43)`** | **`5/5`** · **`0.175 ms`** scan · `3.69 ms` E2E | ✅ `6/6` `.so` + `6/6` v6/v7 · **`1,466.3 GB/s`** H4-Chirp (PRO 6000) |
| **AMD RDNA 3 (RX 7000 / W7900D)** | `gfx1100` | **RX 7900 XTX 24 GB** & **W7900D 48 GB** *(ROCm 7.2 HIP)* | **`0.121 ms`** (`3.32×` vs rocBLAS) · **125B `38.61 tok/s` (`PPL 7.18`) / 185B `25.64 tok/s` (`PPL 4.01`)** | **`5/5`** · **`0.229 ms`** scan · `3.44 ms` E2E | ✅ `4/4` HIP `.so` + `6/6` v6 · **`758.2 GB/s`** H4-Chirp (W7900D) |
| **AMD RDNA 4 (RX 9000)** | `gfx1201` | **RX 9070 XT 16 GB** *(ROCm 7.14 HIP)* | **`0.156 ms`** (**`1.90×`** vs rocBLAS!) | **`5/5`** · **`0.261 ms`** scan · **`2.30 ms`** E2E | ✅ `4/4` HIP `.so` + `6/6` v6 · **`524.2 GB/s`** H4-Chirp |
| **Hygon DCU (BW, Wave64)** | `gfx936` | **Hygon DCU BW 64 GB** *(DTK 25.04 / HIP 6.1)* | **125B `24.83 ms/tok`** & **185B `14.31 ms/tok`** (`cos 1.0000`) | **`5/5`** · **`0.257 ms`** scan · `3.40 ms` NVMe | ✅ `4/4` HIP `.so` + `F2-FastReg` (`1.5b`/`2.0b`) · **`556.2 GB/s`** H4-Chirp |
| **Ampere DC (`A100`) / Hopper (`H100` compile-ready)** | `sm_80` *(live)* / `sm_90` | **NVIDIA A100-SXM4-40GB** *(CUDA 13.0)* | **125B `11.79 ms/tok`** (`27.78 GiB`, `0` NaN) | Universal `100 KB` SMEM | ✅ `6/6` `.so` clean native build & 125B live verified ([probe](results/v0.6/hbm_sweetspot_probe_results.json)) |

> Raw verification JSONs for the architectures and checkpoints above are committed in [`results/v0.6/`](results/v0.6/README.md) and [`results/v0.7/`](results/v0.7/README.md).

---

## Multi-GPU `DP × EP` (Open-Source Consumer CUDA/HIP) & 7-Platform Cross-Architecture Verification

WarpBit v0.7 cleanly separates **reproducible open-source consumer/workstation multi-GPU kernels & scheduling** (`AGPL-3.0`) from **proprietary domestic-accelerator commercial backends** ([`docs/MULTI_GPU_EP.md`](docs/MULTI_GPU_EP.md)):

- **Open-Source Consumer CUDA / AMD ROCm HIP Multi-GPU Module (Included in This Repo)**:
  - [`csrc/warpbit_universal_ep.cu`](csrc/warpbit_universal_ep.cu) (built into `libwarpbit_ep.so` via [`csrc/build.sh`](csrc/build.sh) & [`csrc/build_hip.sh`](csrc/build_hip.sh)): pre-rotated `x_rot_f16` (`Rand-Sign H_128`), zero warp/wave tail-waste lane allocation (`L_GU=8`, `L_DN=8` or `2` for `ng_i=18`), static-grid CUDA/HIP-Graph-safe expert token grouping with `T_TILE=4/8` weight reuse, and single-kernel fused `mHC` post-mix.
  - [`warpbit/v7_ep.py`](warpbit/v7_ep.py) + [`tests/unit/test_v7_ep_scheduler.py`](tests/unit/test_v7_ep_scheduler.py): generic `EPTopology` (`EP=1/2/4/8`, `DP2×EP4`, `DP4×EP2`), graph-safe `WarpBitEPMoELayer`, and `10/10` unit tests (`pytest tests/unit/test_v7_ep_scheduler.py`, `EP=2/4` vs `EP=1` cosine `> 0.999999`).

### A. Single-Node 8× Hygon DCU BW (`gfx936`, 64 GB/card) Trillion-Parameter Cluster Telemetry *(Commercial Edition)*

| Deployment Topology (One 8× DCU Node) | Active Params on 1 Node | Weight / Peak VRAM per DCU | `B=1` / Replica (`n=5` median, IQR) | High-Concurrency Peak (`n=3` median) | Accuracy / Parity Gate |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1` 763B (`EP=8`)** | `763B` *(+ `97.3G` CPU Engram)* | `21.84` / `22.18 GiB` | **`16.89`** GPU / `15.72` E2E (`IQR 0.06`) | `B=32`: **`114.29`** (`+76.6%`) · `B=128`: **`160.82`** GPU / `157.87` E2E | **WT2 PPL `4.5309`** (`0` NaN) · `v4 cos=1.000000` |
| **`2× DeepSeek-V4.1` (`DP2×EP4`)** | **`1.526 Trillion`** *(2 replicas)* | `36.94` / `37.26 GiB` *(`26.7G` free!)* | **`15.57`** GPU / `15.19` E2E (`IQR 0.01`) | `128u (64×2)`: **`212.73`** GPU / **`210.30`** E2E (`3.29×` vs old `EP=8`) | `graph_vs_eager cos=0.999975` · `3/3` coherent |
| **`4× GLM-5.3-Flash` (`DP4×EP2`)** | **`1.312 Trillion`** *(4 replicas)* | `40.90` / `52.85 GiB` | **`17.87`** (`IQR 0.04`) · `4u`: `72.08` (`18.02/u`) | `128u`: **`228.00`** (`+73.9%`) · `256u`: **`247.21 tok/s`** | **WT2 PPL `5.4342`** · `3/3` coherent (95 tok) |
| **Dual-Flagship Co-Serve (`EP4 + EP4`)** | **`1.091 Trillion`** *(763B + 328B)* | `36.97G` (DS) / `23.13G` (GLM) | DS `13.83` + GLM `16.62 tok/s` simultaneously | Simultaneous independent serving on ONE 8-card node | `mhc/sparse_attn cos ≥ 0.9999999` |

### B. 6 Domestic Accelerators + NVIDIA RTX 5090 Cross-Architecture Native Verification *(Commercial Backends + CUDA Reference)*

| Accelerator Platform | Native Backend *(No CUDA Translation)* | Native Kernel / `H4` vs FP16 | Multi-Card `EP` Scaling & 8 KB Collective | E2E Model VRAM & Cross-Chip `WT2 PPL` | `WarpInf-F2` 1M Scan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hygon DCU BW** *(8×64 GB)* | Native HIP (`gfx936`) | `v4` 2.3 KB LDS auto-tuner (`+76.6%` B=32) | 8-card `EP8 / DP2×EP4 / DP4×EP2` | 763B `4.5309` · 328B `5.4342` (Full Models) | `0.257 ms` (`5/5`) |
| **Huawei Ascend 910B2** *(4×64 GB)* | Native Ascend C + ACL Graph | `cos=1.0000` native decode | 4-card HCCL `0.299 → 0.0376 ms` (**`7.9×`**) | Qwen3.5-4B `7.93 → 2.96 GiB` (`7.53 tok/s`) | **`0.0725 ms`** (SIMD v2) |
| **MetaX C550** *(2×64 GB)* | Native MACA | Matches FP16 (`37.08` vs `37.43 tok/s`) | `EP=2 B=32 = 1.995×` · MCCL `20.1 µs` | Qwen3-8B `15.26 → 5.72 GiB` · **PPL `12.9649`** | `0.327 ms` |
| **Iluvatar BI-V150** *(2×32 GB)* | Native CoreX | **`2.44×` faster than FP16** (`0.108` vs `0.263 ms`) | `EP=2 = 1.995×` · IXCL **`13.4 µs`** | Qwen3-1.7B `3.79 → 1.84 GiB` (`45.22 tok/s`) | `0.317 ms` |
| **Moore Threads MTT S4000** *(2×48 GB)* | Native MUSA | **`1.23×` faster than FP16** | `EP=2 B=32 = 2.011×` | Qwen3-8B `15.26 → 5.66 GiB` · **PPL `12.9650`** | `0.488 ms` |
| **Enflame S60** *(2×48 GB)* | Native Triton-GCU *(pure Triton)* | Zero-C++ pure Triton pipeline | `EP=2 B=1 = 1.996×` | Qwen3-8B `15.26 → 5.66 GiB` · **PPL `12.9665`** | Native Triton |
| **NVIDIA RTX 5090** *(2×32 GB, Control)* | Native CUDA 12.8 (`sm_120`) | **`2.78×` faster than FP16** | `EP=2 = 1.952×` · PCIe 5.0 `32.6 µs` | Qwen3-8B `15.26 → 5.66 GiB` · **PPL `12.9635`** (`62.69 tok/s`) | **`0.044 ms`** |

> **Honest Engineering Boundaries & Scope Disclosures**:
> 1. **Cluster vs. 2-Card/4-Card Verification Scope**: Full-parameter 763B (`DeepSeek-V4.1-Flash`) & 328B (`GLM-5.3-Flash`) multi-replica runs were executed on the 8×64 GB Hygon DCU BW cluster (`512 GiB` total HBM). On the remaining 5 domestic platforms and RTX 5090 (2× or 4× nodes), verification covers native H4/TCQ kernels (`cos = 1.000000`), 288-expert MoE `EP` scaling, collective micro-latency, `WarpInf-F2` 1M scan, and full E2E Qwen3-8B/4B/1.7B inference — **zero linear extrapolation** is claimed for unmeasured larger nodes.
> 2. **Cross-Architecture Numerical Alignment**: Identical `WarpBit-H4` weights of `Qwen3-8B` across 4 distinct silicon architectures (MetaX MACA, Moore Threads MUSA, Enflame Triton-GCU, NVIDIA RTX 5090 CUDA) yield `WT2 PPL = 12.9635 – 12.9665` (max delta `< 0.003`; FP16 baseline `11.715–11.716`).
> 3. **Platform-Specific Notes**: Enflame S60 ran pure Triton-GCU (no C++ host compiler in container image); RTX 5090 2-card collective used PCIe 5.0 P2P (`32.6 µs`) because container NCCL 2.25.1 had an `sm_120` ABI mismatch against host CUDA 13.3 UMD; `DeepSeek-V4.1` checkpoint `layers.29.ffn.experts.w3.f2_sc_row` (`1.77 MB / 232.09 GiB`) uses deterministic per-expert median row-scale fallback documented in the JSON audit trail.
> 4. **Open-Source vs. Commercial Boundary**: Consumer CUDA/HIP single- and multi-GPU kernels (`csrc/warpbit_universal_ep.cu`, `warpbit/v7_ep.py`) are open-source under `AGPL-3.0`. Domestic native backends (Hygon v4 LDS vault, Ascend C, MACA, CoreX, MUSA, Triton-GCU) and trillion-parameter cluster serving pipelines are licensed separately under [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).

---

## Installation & Quick Start

Requirements: Linux / WSL2, **NVIDIA GPU** (`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_120`, CUDA 12.x/13.x), **AMD Radeon GPU** (`gfx1100` RDNA 3 / `gfx1201` RDNA 4, ROCm ≥ 6.4 / 7.x HIP), **or Hygon DCU** (`gfx936` / `gfx928`, DTK 25.04+ / HIP 6.1+), **PyTorch ≥ 2.5**, Triton ≥ 3.0 (Linux), vLLM ≥ 0.30.

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit

pip install --no-build-isolation -e .
warpbit build      # Auto-detects NVIDIA CUDA (build.sh) or AMD ROCm/HIP (build_hip.sh)!
warpbit doctor     # Verifies GPU, CUDA/HIP libraries, and vLLM integration
warpbit v6-verify  # Runs v0.6 native self-test suite (6/6 PASS on RTX 30/40/50 & AMD RDNA 3/4)
```

```bash
# Serve WarpBit-H4 or WarpBit v0.6 F2 LLMs via OpenAI-compatible vLLM API
warpbit serve /path/to/Qwen3.5-9B-WarpBit-H4 --host 0.0.0.0 --port 8000 --max-model-len 4096 --language-model-only
warpbit serve /path/to/Qwen3.8-27B-WarpBit-v6 --host 0.0.0.0 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.95 --language-model-only
```

---

## Enterprise & Commercial Solutions — WarpBit Vault & Private Quantizer Factory

- **🔒 WarpBit Vault (Closed-Source Commercial SDK)**: Enterprise key management, hardened weight & scale protection, and anti-collusion forensic watermarking. *(Note: the open-source `VaultKey.from_passphrase` implementation in `warpbit/v6/f2_fastreg.py` provides deterministic keyed codebook obfuscation for checkpoint binding, not standalone cryptographic DRM.)*
- **⚡ WarpVec 2.0 Sister Project ([`Lishu-Technologies/WarpVec`](https://github.com/Lishu-Technologies/WarpVec))**: Zero-training, zero-codebook, 0-LUT `__popc` & 384B-Vault vector compression (`64 B/vec`).
- **🏭 Turnkey Compression & Multi-Platform Kernel Engineering**: Private v0.6 / v0.7 native quantizer factory (`H4` / `256S Dual-Pipe` / `1024S 1–2 Bit` / `Polyglot`) and commercial native low-bit kernels + trillion-parameter cluster serving (`DP×EP`, zero-VRAM CPU Engram) for **NVIDIA (RTX 4090 / L40S / A100 / H100 / Blackwell), AMD ROCm, Hygon DCU, Huawei Ascend, MetaX, Iluvatar, Moore Threads, and Enflame**.

For AGPL-free commercial licensing, WarpBit Vault PoC trial keys, or enterprise model compression:
- **Email**: [founder@lishudijun.com](mailto:founder@lishudijun.com)
- **WeChat**: `MG31t96`

---

## License & Upstream Model Licenses

**WarpBit** inference runtime and CUDA/HIP/Triton kernels are dual-licensed under the [**GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**](LICENSE) and a [**Commercial License**](COMMERCIAL_LICENSE.md).

Pre-quantized derivative checkpoints remain strictly governed by their respective upstream base-model licenses (including non-commercial or territorial restrictions where applicable, e.g.: `Qwen` / `Wan` — Apache-2.0; `GLM` — MIT; `FLUX.2-dev` — Black Forest Labs Non-Commercial License; `HunyuanVideo` — Tencent Hunyuan Community License; `Gemma-4` — Gemma Terms of Use; `LTX` & `MiniMax` — respective upstream model licenses). Please verify upstream terms before commercial deployment.
