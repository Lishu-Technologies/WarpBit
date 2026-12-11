# WarpBit-T2.5 (`2.5-bit` Dual-Pipeline Bitshift Trellis) Architecture Deep-Dive

## 1. Motivation: Fitting 27B-Class Models into 12 GB VRAM

An unquantized `Qwen3.5-27B` model requires `50.1 GiB` (BF16). Even at standard 4-bit (`~15–17 GiB`), it cannot fit on a single 12 GB consumer GPU. **WarpBit-T2.5** compresses the entire 27B model into **`8.28 GiB` GPU-resident VRAM** (`6.05×` compression), leaving `2.48 GiB` free for KV Cache while running at **`24.5 tok/s`** and **beating unquantized BF16 9B in accuracy**.

## 2. Three-Tier Heterogeneous Memory Layout

| Component | Parameter Share | Encoding | GPU VRAM |
| :--- | :---: | :--- | :---: |
| `embed_tokens` | `1.27B` | `4.125-bit` in `cudaHostAllocMapped` Pinned Host RAM | **`0.00 GiB`** *(655.6 MB host)* |
| **64 Decoder Layers** | `24.35B` | **`2.5-bit` 256-State Irwin-Hall Bitshift Trellis** (`2.625 b/w`) | **`7.44 GiB`** |
| `lm_head` | `1.27B` | **`4.125-bit` H4-G128-GPTQ** (`314 GB/s`) | **`0.61 GiB`** |
| Norms / Conv1d / Rotary | `<0.05B` | FP16 / FP32 | **`~0.23 GiB`** |
| **Total GPU Resident** | **`26.9B`** | **Hybrid Heterogeneous** | **`8.28 GiB`** |

## 3. 2.5-bit Irwin-Hall Bitshift Trellis Encoding

- Each group of 128 Hadamard-rotated weights is encoded over a **256-state (`L=13` sliding window) Trellis** using exact GPU Viterbi dynamic programming combined with **Block-LDLQ** Hessian error feedback.
- Bit storage is split cleanly into coalesced `256-col` pre-interleaved **`t_u4`** (4-bit lane payloads) and **`t_u1`** (1-bit transition stream), passing state across warp lanes in **1 cycle via `__shfl_up_sync`** with zero extra state bits.

## 4. Dual-Pipeline Heterogeneous `B=1` CUDA Kernel (`243–258 GB/s`)

Single-request (`B=1`) decoding is strictly memory-bandwidth and instruction-issue bound on consumer GPUs. Instead of overloading a single execution unit, `t25_trellis_kernels.cu` splits warp work across **two orthogonal hardware pipelines concurrently**:
- **62.5% LSU Shared-Memory Table Pipeline**: `32 KB` conflict-free `smem_lut` lookup;
- **37.5% INT32 ALU Register Pipeline**: pure arithmetic `ih_decode` with zero shared-memory traffic.

On RTX 3060 (`sm_86`, raw DRAM read ceiling `321.2 GB/s`), this cuts total 64-layer linear time from `59.47 ms` (`134.4 GB/s`) down to **`32.84 ms` (`243.3 GB/s`, `gate_up` peaking at `258.3 GB/s`)**. For `batch >= 2`, the kernel automatically switches to the Tensor Core `mma.m16n8k16` path.

---

## 5. WarpBit v0.2: 1024-State 0-LUT NLFSR-Trellis (`T2.5-1024S`) & `DiT_X10` for Video DiTs

To push 2.50-bit vector quantization from `14.00 dB` (256-state De Bruijn) straight up to the **`15.05 dB` Gaussian Shannon rate-distortion ceiling**, WarpBit v0.2 introduces **`T2.5-1024S`** (`csrc/t25_1024s_kernels.cu`):

- **10-bit Bijective NLFSR Transition (`1024` states × `32` branches = `32,768` edges)**:
  - Each step consumes 5 bits (`u_t ∈ [0..31]`) and emits 2 near-Gaussian weights `(w0, w1)` via pure-register 4-nibble Irwin-Hall hashing (`2.500 b/w` payload; `2.750 b/w` including per-128-weight optimal initial state `s0` & FP16 scale).
  - Reaches **`14.801 dB` weight-domain SQNR (`98.34%` of the `15.05 dB` Shannon bound)** — gaining **`+0.80 dB`** over 256-state De Bruijn (`14.00 dB`) and **`+0.70 dB`** over 1024-state De Bruijn shift registers (`14.10 dB`).
- **Why 256-State Dominates `B=1` LLMs While 1024-State Dominates Video DiTs**:
  - **Text LLMs (`B=1` decode, e.g., `Qwen3.5-27B`)**: `256-state` (`8,192` edges = `32 KB` `uint32_t`) fits 100% inside Shared Memory on every NVIDIA GPU (`3060/4090/5090/A100/H100`), uses a 1-cycle shift transition (`4` threads/group parallel), and avoids storing `s0` (`2.625 b/w` vs `2.750 b/w`) — sustaining **`243–258 GB/s` (`24.51 tok/s` on RTX 3060)**. In contrast, `1024-state` (`32,768` edges = `128 KB` `uint32_t`) overflows `99 KB` consumer SMEM & L1 cache on random weights and requires serial NLFSR stepping, capping RTX 3060 `B=1` decode at `~14.4 tok/s` (`1-IMUL`) for virtually identical NLL (`1.9774` vs `1.9783`).
  - **Video DiTs (`M = 8,192–32,768`, e.g., `Wan2.2 27B`, `LTX-2 19B`, `HunyuanVideo-13B`)**: Weights are decompressed once per denoising step and fed into large cuBLAS FP16 Tensor Core GEMMs (`< 5%` decompression overhead). Thus **`T2.5-1024S-X10`** (1024-state 0-LUT + automatic Cross-Attention & Trajectory `H4` anchoring) delivers **`+4.74 dB` Video PSNR** on `LTX-2 19B` (`19.29 -> 24.03 dB`, `2.4×` faster than H4!) and slashes weighted RMSE on `HunyuanVideo-13B` (`20.83% -> 15.70%`) and `Wan2.2 27B MoE` (`20.13% -> 17.27%`) with virtually zero speed loss!
