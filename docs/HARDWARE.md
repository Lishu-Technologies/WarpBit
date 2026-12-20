# WarpBit v0.9 Hardware Compatibility & Multi-Platform Verification

WarpBit provides a **single-source open-source CUDA (`sm_75`–`sm_120`) + AMD ROCm/HIP (`gfx1100`–`gfx942`) + Hygon DCU (`gfx926/928/936`) kernel layer** (`csrc/warpbit_compat.h`, `csrc/f2_256s_dualpipe.cu`, `csrc/nemotron_fast_kernels.cu`, `csrc/warpbit_universal_ep.cu`, `csrc/build.sh`, `csrc/build_hip.sh`) alongside **separately licensed commercial native backends** for 6 domestic AI accelerators (including zero-extra-bit `Tail-Biting ShortChain-16` WAVA-3, `+1.398 dB`).

---

## 1. Open-Source CUDA & AMD ROCm/HIP Verified Targets

| Architecture | Target ISA | Live Silicon / Compile Verified | Key Verified Result | Raw JSON |
| :--- | :---: | :--- | :--- | :---: |
| **NVIDIA Turing (RTX 20 / T4)** | `sm_75` | Cross-compile verified (software-BF16 via `warpbit_compat.h`) | Full 9-lib build (`build.sh`) incl. `libwarpbit_nemotron.so` & `2.00b/2.50b/H4` MoE | — |
| **NVIDIA RTX 30 (Ampere)** | `sm_86` | RTX 3060 12 GB (CUDA 13.0) | Qwen3.5-9B 415.67 tok/s (B=16); 27B 22.42 tok/s; Mamba-2 fused 24.1 µs/layer; 1M NIAH 5/5 | [`results/v0.6/`](../results/v0.6/README.md) |
| **NVIDIA RTX 40 / L4 (Ada)** | `sm_89` | RTX 4090 24 GB & L4 24 GB | Nemotron-30B-A3B **114.45 tok/s** (T2.5) / **58.33 tok/s** (H4); Qwen2.5-7B **58.7–70.5 tok/s**; MiniMax-H3 0.79 s/pass | [`results/v0.9/`](../results/v0.9/bench_nemotron_v9_merged.json) |
| **NVIDIA RTX 50 / PRO (Blackwell)** | `sm_120` | RTX 5070 12 GB, RTX 5090 32 GB, RTX PRO 6000 96 GB | 125B 105.06 tok/s; 185B 77.47 tok/s; 328B v0.7 46.76 tok/s (PPL 5.4342); H4 1,466 GB/s | [`results/v0.7/`](../results/v0.7/README.md) |
| **NVIDIA A100 / H100** | `sm_80` / `sm_90` | A100-SXM4-40GB (live) / H100 cross-compile verified | 125B 11.79 ms/tok (27.78 GiB, 0 NaN); full v0.9 17-model Qwen2.5-7B accuracy eval | [`results/v0.9/`](../results/v0.9/bench_v9_qwen25_7b_external_showdown.json) |
| **AMD RDNA 3 / CDNA** | `gfx1100`, `gfx90a`, `gfx942` | RX 7900 XTX 24 GB & W7900D 48 GB (ROCm 7.2) | 125B 38.61 tok/s (PPL 7.18); 185B 25.64 tok/s (PPL 4.01); H4 758.2 GB/s; `build_hip.sh` builds all 7 HIP libs incl. `libwarpbit_nemotron.so` | [`verify_amd_w7900d_turbo_v5.json`](../results/v0.6/verify_amd_w7900d_turbo_v5.json) |
| **AMD RDNA 4** | `gfx1200`, `gfx1201` | RX 9070 XT 16 GB (ROCm 7.14) | F2-FastReg-v3 0.156 ms (1.90x vs rocBLAS); 1M scan 0.261 ms; H4 524.2 GB/s | [`verify_amd_rdna4_gfx1201.json`](../results/v0.6/verify_amd_rdna4_gfx1201.json) |
| **Hygon DCU (Wave64)** | `gfx926`, `gfx928`, `gfx936` | Hygon DCU BW 64 GB (DTK 25.04 / HIP 6.1) | Open-source `build_hip.sh` builds all 7 `.so` incl. `libwarpbit_ep.so` & `libwarpbit_nemotron.so`; H4 556.2 GB/s | [`verify_hygon_dcu_gfx936.json`](../results/v0.6/verify_hygon_dcu_gfx936.json) |

---

## 2. Single-Node 8x Hygon DCU BW Trillion-Parameter Cluster Telemetry (Commercial Edition)

| Topology (One 8x 64 GB DCU Node) | Resident Params | VRAM / DCU (Weight / Peak) | B=1 / Replica (n=5 median, IQR) | High-Concurrency Peak (n=3 median) | Accuracy / Parity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DeepSeek-V4.1 763B (`EP=8`)** | 763B (+ 97.3G CPU Engram) | 21.84 / 22.18 GiB | 16.89 GPU / 15.72 E2E (IQR 0.06) | B=32: **114.29** (+76.6%); B=128: **160.82** GPU / 157.87 E2E | WT2 PPL **4.5309** (0 NaN), v4 cos=1.000000 |
| **2x DeepSeek-V4.1 (`DP2xEP4`)** | **1.526 Trillion** | 36.94 / 37.26 GiB (26.7G free) | 15.57 GPU / 15.19 E2E (IQR 0.01) | 128u (64x2): **212.73** GPU / **210.30** E2E | graph_vs_eager cos=0.999975, 3/3 coherent |
| **4x GLM-5.3-Flash (`DP4xEP2`)** | **1.312 Trillion** | 40.90 / 52.85 GiB | 17.87 (IQR 0.04); 4u: 72.08 | 128u: **228.00** (+73.9%); 256u: **247.21 tok/s** | WT2 PPL **5.4342**, 3/3 coherent |
| **Dual-Flagship Co-Serve (`EP4+EP4`)** | **1.091 Trillion** (763B + 328B) | 36.97G (DS) / 23.13G (GLM) | DS 13.83 + GLM 16.62 tok/s live | Independent live serving on 1 node | mhc/sparse_attn cos >= 0.9999999 |

---

## 3. 6 Domestic Accelerators + RTX 5090 Cross-Architecture Verification (Commercial Backends + CUDA Control)

| Platform | Native Stack (No CUDA Translation) | Native Kernel vs FP16 | Multi-Card EP & 8 KB Collective | E2E Model VRAM & Cross-Chip WT2 PPL | WarpInf-F2 1M Scan |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Hygon DCU BW** (8x64 GB) | Native HIP (`gfx936`) | v4 2.3 KB LDS auto-tuner (+76.6% B=32) | 8-card EP8 / DP2xEP4 / DP4xEP2 | 763B PPL 4.5309; 328B PPL 5.4342 | 0.257 ms |
| **Huawei Ascend 910B2** (4x64 GB) | Native Ascend C + ACL Graph | cos=1.0000 native decode | 4-card HCCL 0.299 -> 0.0376 ms (**7.9x**) | Qwen3.5-4B 7.93 -> 2.96 GiB (7.53 tok/s) | 0.0725 ms |
| **MetaX C550** (2x64 GB) | Native MACA | Matches FP16 (37.08 vs 37.43 tok/s) | EP=2 B=32: 1.995x; MCCL 20.1 us | Qwen3-8B 15.26 -> 5.72 GiB; **PPL 12.9649** | 0.327 ms |
| **Iluvatar BI-V150** (2x32 GB) | Native CoreX | **2.44x** faster than FP16 | EP=2: 1.995x; IXCL 13.4 us | Qwen3-1.7B 3.79 -> 1.84 GiB (45.22 tok/s) | 0.317 ms |
| **Moore Threads MTT S4000** (2x48 GB) | Native MUSA | **1.23x** faster than FP16 | EP=2 B=32: 2.011x | Qwen3-8B 15.26 -> 5.66 GiB; **PPL 12.9650** | 0.488 ms |
| **Enflame S60** (2x48 GB) | Pure Triton-GCU | Zero-C++ pure Triton pipeline | EP=2 B=1: 1.996x | Qwen3-8B 15.26 -> 5.66 GiB; **PPL 12.9665** | Native Triton |
| **NVIDIA RTX 5090** (2x32 GB, Control) | Native CUDA 12.8 (`sm_120`) | **2.78x** faster than FP16 | EP=2: 1.952x; PCIe 5.0 32.6 us | Qwen3-8B 15.26 -> 5.66 GiB; **PPL 12.9635** | 0.044 ms |

### Honest Boundary Disclosures
1. **Cluster vs. 2/4-Card Scope**: Full-parameter 763B/328B trillion-scale multi-replica runs were executed on the 8x64 GB Hygon DCU BW cluster (512 GiB HBM). On the remaining 5 domestic platforms and RTX 5090 (2x or 4x nodes), verification covers native kernels (cos = 1.000000), 288-expert MoE EP scaling, collective micro-latency, 1M scan, and E2E Qwen3-8B/4B/1.7B inference — zero linear extrapolation is claimed.
2. **Cross-Chip Numerical Alignment**: Identical `WarpBit-H4` weights of `Qwen3-8B` across MetaX MACA, Moore Threads MUSA, Enflame Triton-GCU, and NVIDIA RTX 5090 CUDA produce WT2 PPL `12.9635 – 12.9665` (max delta `< 0.003`; FP16 baseline `11.715–11.716`).
3. **Platform-Specific Notes**: Enflame S60 ran pure Triton-GCU (no C++ host compiler in image); RTX 5090 2-card collective used PCIe 5.0 P2P (32.6 us) due to container NCCL 2.25.1 vs CUDA 13.3 UMD `sm_120` ABI mismatch; DeepSeek-V4.1 `layers.29.ffn.experts.w3.f2_sc_row` (1.77 MB / 232.09 GiB) uses deterministic per-expert median row-scale fallback (`WT2 PPL 4.5309`, 0 NaN).
4. **Open-Source vs. Commercial Boundary**: Consumer NVIDIA CUDA, AMD ROCm/HIP, and Hygon HIP builds (`csrc/warpbit_universal_ep.cu`, `warpbit/v7_ep.py`) are open-source under `AGPL-3.0`. Hardware-tuned domestic commercial kernels (Hygon v4 LDS vault, Ascend C, MACA, CoreX, MUSA, Triton-GCU) and trillion-parameter cluster serving pipelines are licensed separately under [`COMMERCIAL_LICENSE.md`](../COMMERCIAL_LICENSE.md).

---

## 4. WarpInf-F2 Tiered Context Capacity (Bounded Tier-1 GPU Pool + Tier-2 NVMe Spillover)

| Track (RTX 3060 12 GB / 8 GB) | Tier-1 VRAM Budget | FP16 KV @ 1M | WarpInf-F2 2-Bit @ 1M | Tier-1 GPU Capacity | Tier-2 Extension |
| :--- | :---: | :---: | :---: | :---: | :--- |
| H4 (`Qwen3.5-9B`, 4.30 GiB) | 6.50 GiB | 32.0 GiB (OOM) | 4.50 GiB | 1,390,976 tokens | Pinned-RAM / NVMe `os.pread` |
| 256S Dual-Pipe (`Qwen3.8-27B`, 8.14 GiB) | 2.80 GiB | 64.0 GiB (OOM) | 9.00 GiB | 240,640 tokens | Pinned-RAM / NVMe `os.pread` |
| 1024S MoE (`Qwen4-35B-A3B`, 6.92 GiB) | 2.79 GiB (auto) | 20.0 GiB (OOM) | 2.81 GiB | 920,384 tokens | Pinned-RAM / NVMe `os.pread` |
| Tight 8 GB Consumer GPU | 1.00 GiB | 20.0 GiB (OOM) | 2.81 GiB | 277,184 tokens | Pinned-RAM / NVMe `os.pread` |

*Note*: 1M NIAH scan (`0.506 ms` on RTX 3060, `5/5` hits at strict `alpha=1.0`, [raw JSON](../results/v0.6/verify_warpinf_f2_infinite.json)) uses exact Quest-style per-channel min/max box upper bounds (Tang et al., ICML 2024) on a bounded Tier-1 GPU KV pool plus a lightweight `O(N/page)` metadata index.
