# Model Card: Wan2.2-I2V-A14B (`WarpBit 4b`)

- **Modality / Architecture**: Image-to-Video / Dual-Expert DiT (`14B + 14B`)
- **Format**: Compressed GGUF (`7.40 GiB + 6.01 GiB = 13.41 GiB`, combined backbone avg `3.82 bpw`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/Wan2.2-I2V-A14B-WarpBit-4b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/Wan2.2-I2V-A14B-WarpBit-4b-GGUF
- **ComfyUI 1-Click Support**: Clone this repository into `ComfyUI/custom_nodes/ComfyUI-WarpBit` and load via `WarpBitLoaderGGUF` + `WarpBitRuntimeLoRALoader` (Windows `.dll` & Linux `.so` auto-downloaded on first run).

## Measured Runtime Profile (NVIDIA L4, 24 GB)

| Metric | Measured Value |
| :--- | :--- |
| File Size (High + Low Noise Experts) | `7.40 GiB + 6.01 GiB = 13.41 GiB` |
| Dual 14B + Dual LoRA Resident VRAM | `14.87 GiB` |
| Peak VRAM (`480P x 49f`, dual-resident) | `18.96 GiB` (single-expert mode: `12.37 GiB`) |
| Step Latency (`480P x 49f`, 8-step LoRA, dual-resident) | `26.7s / 27.1s` per step |
| Step Latency (`480P x 81f`, single-expert) | `48.95s` per step |
| Step Latency (`720P x 49f`, single-expert) | `78.89s` per step |
| Reload Consistency Diff | `0.0` |

## Key Notes
- Supports zero-merge runtime attachment of 8-step acceleration LoRAs without modifying compressed weights.
- **Low-VRAM Tiered Loading**: Recommended VRAM remains **24 GB dual-resident / 16 GB single-expert**. On tighter GPUs (e.g. 12 GB), `ComfyUI-WarpBit` (`memory_mode: auto`) automatically switches to double-buffered **pinned-RAM per-layer streaming** (`disk -> pinned RAM once at load -> 2-slot async GPU staging`), preventing OOM with **reduced generation speed** (PCIe H2D transfer overhead).

## Upstream License Notice
Please comply with the original upstream Wan2.2 model license and the terms listed on the model repository page.
