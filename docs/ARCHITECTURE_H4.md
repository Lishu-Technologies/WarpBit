# WarpBit-H4 (`H4-G128-GPTQ`) Architecture Deep-Dive

## 1. Design Motivation

Conventional 4-bit inference stacks hit two walls on consumer and mid-range datacenter GPUs:
1. **System Memory Wall**: Leaving `embed_tokens`, `lm_head`, and linear-attention projections in BF16/FP16 bloats a 9B model to ~7.5 GiB, leaving minimal KV Cache room on 12 GB–16 GB cards.
2. **Microarchitectural Bandwidth Wall**: Shared-memory lookup tables (`smem_lut[idx]`) suffer 3–4× bank conflicts across 32 warp lanes on Ampere/Ada GPUs, capping effective memory bandwidth to ~35–40% of DRAM peak.

**WarpBit-H4** eliminates both walls by compressing **100% of linear layers + `embed_tokens` + `lm_head`** into `4.125 bits/weight` and executing dequantization purely inside GPU registers.

## 2. Weight Encoding (`4.125 bits/weight`)

For every 2D projection $W \in \mathbb{R}^{R \times K}$ (`R % 16 == 0, K % 128 == 0`):
- **Block-128 Orthogonal Rotation**: Each 128-element K-group is rotated offline via an orthonormal Fast Walsh-Hadamard Transform ($H_{128}$), dispersing heavy-tailed channel outliers into near-Gaussian blocks.
- **Symmetric MSE-Optimal INT4 + FP16 Group Scale**: Each 128-element group stores 128 signed 4-bit weights (`64 bytes`) + 1 FP16 scale (`2 bytes`) = `66 bytes / 128 weights = 4.125 bits/weight`.
- **Hadamard-Domain Hessian GPTQ**: Optional offline calibration (`quant/quantize_h4_gptq.py`) applies sequential Cholesky-damped error feedback directly inside the rotated domain, cutting NLL degradation by **82.9%–88.1%** with zero runtime change.
- **Tensor-Core-Native Tiling (`h4_qt`)**: Packed into `16 × 16` MMA tiles so warp threads issue 100% coalesced 128-bit `LDG.E.128` vector loads.

## 3. Online CUDA Execution Pipeline

1. **Zero-Shared-Memory Warp-Shuffle FWHT-128 (`launch_h4_fwht128_fp16`)**:
   - Performs the 7-stage butterfly directly via `__shfl_xor_sync` inside registers (0 bytes shared memory).
   - Measured latency on RTX 3060 (`B=8, K=4096`): **`3.40 µs`**.
2. **Zero-LUT Register Unpack + Tensor Core MMA (`launch_h4_project_fp16`)**:
   - Unpacks 4-bit nibbles directly to IEEE-754 FP16 pairs using PTX `lop3.b32` + `add.rn.f16x2` magic-bias arithmetic — **zero shared memory LUT, zero bank conflicts**.
   - Feeds unpacked fragments directly into `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
   - Measured bandwidth on RTX 3060 (`lm_head [248320, 4096]`): **`314.3 GB/s`** (`87.3%` of `360 GB/s` spec peak).
3. **Large-M Prefill Fast Path (`M > 8`)**:
   - Reuses a single `201 MB` FP16 scratch buffer to decode tiled weights on-the-fly (`launch_h4_decode_from_tiled_fp16`) and dispatch straight to cuBLAS GEMM, keeping peak memory flat.
