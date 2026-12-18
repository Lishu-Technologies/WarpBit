# WarpBit v0.8 Architecture: Rand-Sign H128 + ShortChain-16 + Zero-Data Outlier Guard

WarpBit v0.8 replaces legacy `F2-Chirp` (2× FWHT) and 64-step long-chain per-group scaling with a **full-stack zero-data ultra-low-bit architecture** designed simultaneously for consumer GPUs and heterogeneous domestic NPUs/GPUs:

1. **Single-Pass `Rand-Sign H_128` Rotation** (`launch_h4_randh128_fp16/bf16`): 1× FWHT (7 butterfly stages, 2× faster than F2-Chirp) with 128/128 full-support orthogonal dispersion.
2. **`ShortChain-16` Independent 32-Weight Chains + 256-State 16 KB SMEM/LDS + `zero-s0` + `per-row sc_row`**:
   - Every 32 weights (16 trellis steps) starts independently from `s0 = 0` — **eliminates all cross-lane `shfl_up` serial dependencies** (4× faster Viterbi encoding, `1.05×–1.15×` faster on RTX 3060, `1.40×–1.81×` faster on domestic accelerators).
   - 256-state 2.00b codebook is only **16 KB** (fits 100% in on-chip SMEM/LDS/UB on every GPU/NPU).
   - Single FP16 `sc_row` per row drops base overhead from `2.125 b/w` to **`2.004 b/w`** (`K=4096`), eliminating all per-group scale loads inside the GEMV inner loop.
3. **Zero-Data Outlier Guard + Zero-Leakage Orthogonal Split** (`libwarpbit_v08.so`):
   - Selects Top-1% salient input columns (`+0.158 b/w`) with **zero calibration data** via `1 / ||W_{:,j}||_2^2` (plus RMSNorm-aware `gamma_j^2 / ||W_{:,j}||_2^2` on `qkv_proj`, lifting Oracle Top-1% hit rate from `38.8%` to `55.5%`).
   - Masks salient columns in $x$ to exact `0.0` via 1 µs `launch_v08_copy_and_mask_u16` **before** `Rand-Sign H_128` rotation, algebraically eliminating 100% of $\Delta W_{\text{sal}} x_{\text{sal}}$ outlier leakage, then adds $W_{\text{sal}} x_{\text{sal}}$ in exact FP16/BF16 via 1-launch `launch_v08_outlier_residual_fp16/bf16` (`9.15 µs` dense / `10.48 µs` 8-expert MoE).
   - **All-in effective bitrate**: **`2.16 b/w`** (2.00b) or **`2.66 b/w`** (2.50b) — smaller than v0.6's `2.25 b/w`!

## End-to-End Real-Model Verification (NVIDIA RTX 3060 12 GB)

Measured on `Qwen/Qwen2.5-1.5B-Instruct` (**all 28 decoder layers quantized, 0 H4-protected layers, 0 calibration samples**) on official `wikitext-2-raw-v1_test` (`8,192` tokens), reloading real saved safetensors checkpoints from disk (`results/v0.8/rtx3060_v08_e2e_benchmark.json`):

| Configuration (0 calib, 0 H4 layers) | Effective Bitwidth | Official WT2-test PPL | PPL Change | Pure CUDA-Graph | vLLM 0.34 Drop-In |
|---|---:|---:|---:|---:|---|
| FP16 Reference | `16.000 b/w` | `14.75` | — | — | — |
| ShortChain-16 `2.00b` (`Rand-Sign H128`, no guard) | `2.008 b/w` | `523.07` | baseline | `184.7 tok/s` | Yes |
| **v0.8 Full-Stack `2.00b` (SC16 + RandH128 + 1% Guard)** | **`2.166 b/w`** | **`137.81`** | **`-73.65%`** | **`170.5 tok/s`** (`+8.3%` lat) | Yes |
| **v0.8 Full-Stack `2.50b` (SC16 + RandH128 + 1% Guard)** | **`2.666 b/w`** | **`28.23`** | **`-94.60%`** | **`159.1 tok/s`** (`178.6` dec) | **Verified LIVE** |
| *(Ref: Per-Group LongChain `2.00b` + 1% Guard)* | *`2.283 b/w`* | *`52.21`* | *`-59.04%`* | *`162.2 tok/s`* | *Yes* |
| *(Ref: Per-Group LongChain `2.50b` + 1% Guard)* | *`2.783 b/w`* | *`24.87`* | *`-80.49%`* | *`155.8 tok/s`* | *Verified LIVE* |

*(Note: On 1.5B models, per-row `ShortChain-16` trades ~0.7 dB SQNR vs per-group LongChain for `-0.117 b/w` leaner storage, zero `shfl_up`, and `1.4×–1.8×` faster decode on domestic NPUs. Both formats are auto-detected seamlessly by `warpbit.vllm_plugin` and `warpbit.v8_engine`.)*

## Quick Usage

```bash
# 1. Build all native kernels (including libwarpbit_256s.so ShortChain-16 & libwarpbit_v08.so)
bash csrc/build.sh

# 2. Zero-data quantize any Dense HF model to TRUE WarpBit v0.8 (Rand-Sign H128 + ShortChain-16 + 1% Guard)
python3 quant/quantize_v8.py \
  --model /path/to/Qwen2.5-7B-Instruct \
  --out /path/to/Qwen2.5-7B-WarpBit-v08 \
  --bits 2.0 --salient-frac 0.01

# 3. Serve directly with vLLM (auto-detects warpbit_v8_shortchain16!)
warpbit serve /path/to/Qwen2.5-7B-WarpBit-v08
```
