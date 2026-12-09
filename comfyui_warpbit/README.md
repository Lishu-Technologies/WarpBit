# ComfyUI-WarpBit

Run **Wan2.2-A14B (27B MoE)**, **Wan2.1-14B**, **HunyuanVideo**, **LTX-Video**, and **FLUX** directly on **8–12 GB consumer GPUs (RTX 3060 / 4060 / 3090)** with **zero per-block CPU offloading** using WarpBit's zero-LUT register-level CUDA kernels (`4.125-bit H4` & `2.625-bit T2.5`).

## Key Highlights
- **4.125-bit (`WarpBit-H4`)**: Compresses each 14B Wan expert from `28.6 GiB` (FP16) / `57.1 GiB` (FP32) down to **`~7.2 GiB` VRAM** with only **~4–5% compute overhead** over ideal FP16 Tensor Core cuBLAS.
- **2.625-bit (`WarpBit-T2.5`)**: Compresses each 14B Wan expert down to **`~4.8 GiB` VRAM** — fitting **BOTH 14B experts (28.6B params) simultaneously inside a single 12 GB RTX 3060 (`~9.6 GiB`)** with zero expert swapping.
- **Denoising-Trajectory Protection**: Automatically preserves sensitive `AdaLN / time_embedder / scale_shift_table / patch_embedding / proj_out` layers in lossless precision (`0.9999` cosine similarity vs BF16, preventing temporal flickering & color shift).

## Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Lishu-Technologies/WarpBit ComfyUI-WarpBit
cd ComfyUI-WarpBit
pip install --no-build-isolation -e .
warpbit build
```

## Usage
1. Add the **`WarpBit DiT Loader (4.125-bit H4 / 2.625-bit T2.5)`** node (`WarpBit/DiT` category).
2. Point `warpbit_model_dir` to your downloaded WarpBit-DiT checkpoint directory.
3. Connect `MODEL` directly to standard `KSampler` / `Wan` sampling workflows!
