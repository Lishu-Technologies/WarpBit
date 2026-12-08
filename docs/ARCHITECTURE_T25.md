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
