# WarpBit v0.6 – v0.9 Pre-Quantized Model Zoo (31 Checkpoints)

All 31 checkpoints require **zero external calibration datasets** (v0.6–v0.8 strictly data-free; v0.9 uses pure model self-generated sequences) and are hosted on **HuggingFace (`Jugan1996`)** / **ModelScope (`jugan96`)**.

> **Effective Bitrate Accounting**
> - **v0.6 `1024S` TCQ**: Nominal `1.00 / 1.50 / 2.00 b/w` payload + `0.25 b/w` per-128-group side-info (`s0` int16 + `sc` fp16) = **1.25 / 1.75 / 2.25 b/w effective**.
> - **v0.7 `1024S` TCQ (`Rand-Sign H_128` + `zero-s0` + per-row FP16 `sc_row`)**: **~2.003–2.010 b/w effective** (eliminating `0.246 b/w` of per-group overhead).
> - **`256S` Dual-Pipe**: **2.00 / 2.50 b/w** payload + per-row/group scale.
> - **`WarpBit-H4`**: `4.00 b/w` payload + `0.125 b/w` scale = **4.125 b/w effective**.

---

## 1. Data-Center HBM & Multi-GPU Cluster Flagships (5 Models · 125B–763B MoE)

| Model | Track & Effective Bitrate | GPU HBM Weights | Verified Live Silicon Telemetry | Downloads |
| :--- | :--- | :---: | :--- | :---: |
| **DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0** (763B, 384E + 204B Engram) | v0.7 `2.00b` (**2.003 b/w** eff.) + H4 + CPU-Engram | 134.80 GiB (+ 97.28 GiB CPU mmap) | 8x Hygon DCU (`EP=8`, 21.84 GiB/card): WT2 PPL 4.5309 (0 NaN), 16.89 tok/s (B=1), 114.29 tok/s (B=32), 160.82 tok/s (B=128). `DP2xEP4` (2x763B = 1.526T): 212.73 tok/s GPU / 210.30 E2E (128u) | [HF](https://huggingface.co/Jugan1996/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0) |
| **GLM-5.3-Flash-WarpBit-v0.7-T2.0** (328B, 288E) | v0.7 `2.00b` (**2.006 b/w** eff.) + H4 | 76.37 GiB (Peak 80.57 GiB) | RTX PRO 6000 96 GB (1 card): **46.76 tok/s** (n=5 median, IQR 0.22), WT2 PPL **5.4342** (-40.9% vs v0.6 T1.5). 8x Hygon DCU (`DP4xEP2`, 4x328B = 1.312T): 17.87 tok/s (B=1/rep), **247.21 tok/s** (256u) | [HF](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-v0.7-T2.0) · [MS](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-v0.7-T2.0) |
| **GLM-5.3-Flash-WarpBit-T1.5** (328B, 288E) | v0.6 `1.50b` (**1.75 b/w** eff.) + H4 | 67.33 GiB (Peak 68.93 GiB) | RTX PRO 6000 96 GB (1 card): 49.51 tok/s (n=5 median, IQR 0.35), WT2 PPL 9.1973 (0 NaN), 42L MoE 8.78 ms/tok | [HF](https://huggingface.co/Jugan1996/GLM-5.3-Flash-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/GLM-5.3-Flash-WarpBit-T1.5) |
| **Qwen3.8-Flash-Next-WarpBit-T2.0** (185B, 512E) | v0.6 `2.00b` (**2.25 b/w** eff.) + CPU-PLE | 35.96 GiB (+ 26.82 GiB mmap PLE) | RTX PRO 6000 96 GB: **77.47 tok/s** (IQR 0.01), WT2 PPL **3.9989**. AMD W7900D 48 GB: 25.64 tok/s (PPL 4.0141). DCU 64 GB: 14.31 ms/tok | [HF](https://huggingface.co/Jugan1996/Qwen3.8-Flash-Next-WarpBit-T2.0) · [MS](https://modelscope.cn/models/jugan96/Qwen3.8-Flash-Next-WarpBit-T2.0) |
| **Qwen3.5-122B-A10B-WarpBit-T1.5** (125B, 256E) | v0.6 `1.50b` (**1.75 b/w** eff.) + H4 | 26.92 GiB (8.7x shrink) | RTX PRO 6000 96 GB: **105.06 tok/s** (IQR 0.71), WT2 PPL **7.1861**. AMD W7900D 48 GB: 38.61 tok/s (PPL 7.1762). A100-40G: 11.79 ms/tok | [HF](https://huggingface.co/Jugan1996/Qwen3.5-122B-A10B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen3.5-122B-A10B-WarpBit-T1.5) |

---

## 2. Consumer-GPU LLM & Hybrid MoE Checkpoints (10 Models · 8–24 GB VRAM)

| Model | Nominal / Effective Bitrate | GPU VRAM | Verified Live GPU Result | Downloads |
| :--- | :---: | :---: | :--- | :---: |
| **Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5** (31.4B Hybrid Mamba-2+MoE) | v0.9 `256S 2.50b` + H4 + 0G Cone-Q4 Emb | 10.61 GiB (Peak 10.90) | L4 52L Graph: **114.45 tok/s** (zero `mamba-ssm`, 20/20 parity), WT2 12.02, GSM8K-30 90.0% | [HF](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5) |
| **Nemotron-Cascade-3-30B-A3B-WarpBit-H4** (31.4B Hybrid Mamba-2+MoE) | v0.9 `H4 4.125b` + Lossless BF16 Mamba/Attn | 17.37 GiB (Peak 17.73) | L4 52L Graph: **58.33 tok/s** (69% HBM, 20/20 parity), WT2 **9.26**, ARC-E 78.4%, MMLU 53.9% | [HF](https://huggingface.co/Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-H4) |
| **Qwen3.5-9B-WarpBit-H4** | H4 (`4.125 b/w` eff.) | 4.30 GiB | 67.77 tok/s (B=1), **415.67 tok/s** (B=16, 1K), 79,133 4K KV tokens, WT2 PPL 9.60 | [HF](https://huggingface.co/Jugan1996/Qwen3.5-9B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/Qwen3.5-9B-WarpBit-H4) |
| **Qwen3.8-27B-WarpBit-v6** | 256S Dual-Pipe (`2.50 b/w`) | 8.14 GiB | **22.42 tok/s** (CUDA Graph), WT2 PPL **8.13**, 10/10 Python sanity pass@1 | [HF](https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-v6) · [MS](https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6) |
| **Gemma-4-31B-it-WarpBit-v6** | 256S Dual-Pipe (`2.50 b/w`) | 9.63 GiB | **18.15 tok/s** zero-offload on 12 GB GPU | [HF](https://huggingface.co/Jugan1996/Gemma-4-31B-it-WarpBit-v6) · [MS](https://modelscope.cn/models/jugan96/Gemma-4-31B-it-WarpBit-v6) |
| **Qwen4-35B-A3B-WarpBit-1Bit** (56.8B) | `1.00b` (**1.25 b/w** eff.) | 6.92 GiB | 40.0 tok/s B=1; 58.87 tok/s MTP (greedy-equivalent vs quantized B=1; rare 1-ULP ties), WT2 PPL 15.82 | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-1Bit) · [MS](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-1Bit) |
| **Qwen4-35B-A3B-WarpBit-T1.5** (56.8B) | `1.50b` (**1.75 b/w** eff.) | 8.84 GiB | 37.0 tok/s B=1; 60.27 tok/s MTP (greedy-equivalent vs quantized B=1), WT2 PPL **9.90** | [HF](https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-T1.5) |
| **Qwen3-Omni-30B-A3B-WarpBit-T1.5** | `1.50b` (**1.75 b/w** eff.) | 9.36 GiB | 23.04 tok/s, WT2 PPL 12.99, acoustic-safe 4-tier speech preservation | [HF](https://huggingface.co/Jugan1996/Qwen3-Omni-30B-A3B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen3-Omni-30B-A3B-WarpBit-T1.5) |
| **Qwen3-Coder-30B-A3B-WarpBit-T1.5** | `1.50b` (**1.75 b/w** eff.) | 6.66 GiB | 19.84 tok/s, 9/10 Python sanity pass@1, 8.53x shrink (8 GB GPU ready) | [HF](https://huggingface.co/Jugan1996/Qwen3-Coder-30B-A3B-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/Qwen3-Coder-30B-A3B-WarpBit-T1.5) |
| **GLM-4.7-Flash-WarpBit-T1.5** | `1.50b` (**1.75 b/w** eff.) | 7.02 GiB | 14.38 tok/s, 8/10 Python sanity pass@1, 7.93x shrink (8 GB GPU ready) | [HF](https://huggingface.co/Jugan1996/GLM-4.7-Flash-WarpBit-T1.5) · [MS](https://modelscope.cn/models/jugan96/GLM-4.7-Flash-WarpBit-T1.5) |

---

## 3. Consumer-GPU Image & Video DiT Checkpoints (16 Models · 8–24 GB VRAM)

All DiT checkpoints run zero-offload via `warpbit.dit` (GeForce FP16-acc safe-guard + pure-Triton `WarpBit-SageAttention`).

| Model | Track | GPU Weights | Verified Latency (RTX 3060 12G / RTX 4090 24G) | Downloads |
| :--- | :---: | :---: | :--- | :---: |
| **FLUX.2-dev** (32.2B, 1024x1024) | v6 F2-X10 / H4 | 8.97 / 15.71 GiB | RTX 3060: 11.35 s/pass (cos 0.99948) · RTX 4090: 2.28 s/pass (cos 0.99978) | [T2.5 HF](https://huggingface.co/Jugan1996/FLUX.2-dev-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/FLUX.2-dev-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/FLUX.2-dev-WarpBit-T2.5) |
| **MiniMax-H3-Image** (33.1B, 1024x1024) | v6 F2-X10 / H4 | 9.45 / 16.06 GiB | RTX 3060: 13.25 s/pass (6.53x shrink) · RTX 4090: **0.79 s/pass** (6-step ~4.7s) | [T2.5 HF](https://huggingface.co/Jugan1996/MiniMax-H3-Image-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/MiniMax-H3-Image-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/MiniMax-H3-Image-WarpBit-T2.5) |
| **Qwen-Image-2512** (20B, 1024x1024) | v6 F2-X10 / H4 | 6.40 / 10.08 GiB | RTX 3060: 4.45 s/pass (7.00 GiB peak, cos 0.99996) | [T2.5 HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/Qwen-Image-2512-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/Qwen-Image-2512-WarpBit-T2.5) |
| **LTX-2.5-22B Audio+Video** (768x512x49f) | v6 F2-X10 / H4 | 6.48 / 9.77 GiB | RTX 3060: 4.32 s/pass (7.16 GiB peak) · RTX 4090: **0.91 s/pass** | [T2.5 HF](https://huggingface.co/Jugan1996/LTX-2.5-22B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/LTX-2.5-22B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/LTX-2.5-22B-WarpBit-T2.5) |
| **LTX-2-19B Audio+Video** (768x512x49f) | v6 F2-X10 / H4 | 6.22 / 9.64 GiB | RTX 3060: 4.30 s/pass (6.86 GiB peak, 3.37x vs v0.2) | [T2.5 HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/LTX-2-19B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/LTX-2-19B-WarpBit-T2.5) |
| **Wan2.2-I2V-A14B** (27B MoE, 832x480x33f) | v6 F2-X10 / H4 | 4.56 / 7.26 GiB/exp | RTX 3060: 25.67 s/pass · RTX 4090: **5.36 s/pass** (80/80 Sage) | [T2.5 HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-T2.5) |
| **Wan2.2-T2V-A14B** (27B MoE, 832x480x33f) | v6 F2-X10 / H4 | 4.57 / 7.25 GiB/exp | RTX 3060: 26.87 s/pass (8.11 GiB peak, cos 0.99985) | [T2.5 HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/Wan2.2-T2V-A14B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/Wan2.2-T2V-A14B-WarpBit-T2.5) |
| **HunyuanVideo-13B** (768x448x33f) | v6 F2-X10 / H4 | 4.94 / 6.72 GiB | RTX 3060: 15.31 s/step (7.11 GiB peak, 3.26x vs v0.2) | [T2.5 HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-T2.5) · [H4 HF](https://huggingface.co/Jugan1996/HunyuanVideo-13B-WarpBit-H4) · [MS](https://modelscope.cn/models/jugan96/HunyuanVideo-13B-WarpBit-T2.5) |

---

## 4. Upstream Model Licenses & Methodological Notes

- **Evaluation protocol**: WikiText-2 PPL figures reported above use the `16,352`-token (`32 x 511`, `ctx=512`) test subset of `wikitext-2-raw-v1` (not directly comparable to full-test-set `ctx=2048` literature PPL). Single-pass DiT cosine similarity does not substitute for multi-step LPIPS/FID evaluation. See [`results/`](../results/README.md) for unmodified JSON logs.
- **Upstream licenses**: Derivative checkpoints remain governed by their upstream base-model licenses (`Qwen` / `Wan`: Apache-2.0; `GLM` / `DeepSeek`: MIT; `FLUX.2-dev`: Black Forest Labs Non-Commercial License; `HunyuanVideo`: Tencent Hunyuan Community License; `Gemma-4`: Gemma Terms of Use; `LTX` & `MiniMax`: respective upstream terms).
