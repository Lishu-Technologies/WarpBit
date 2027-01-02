# Model Card: Z-Image-Turbo (`WarpBit 6.5b`)

- **Modality / Architecture**: Text-to-Image / DiT
- **Format**: Single-file compressed GGUF (`4.80 GiB`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/Z-Image-Turbo-WarpBit-6.5b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/Z-Image-Turbo-WarpBit-6.5b-GGUF
- **ComfyUI 1-Click Support**: Clone this repository into `ComfyUI/custom_nodes/ComfyUI-WarpBit` and load via `WarpBitLoaderGGUF` (Windows `.dll` & Linux `.so` auto-downloaded on first run).

## Measured Runtime Profile (NVIDIA L4, 24 GB)

| Metric | Measured Value |
| :--- | :--- |
| File Size | `4.80 GiB` |
| DiT Weight VRAM | `4.84 GiB` (`-57.8%` vs BF16) |
| Full Pipeline Peak VRAM | `13.04 GiB` (vs `19.77 GiB` BF16) |
| `1024 x 1024` (9 steps) | `14.65s` (`96.0%` of BF16 speed) |
| `2048 x 1024` (9 steps) | `30.40s` (`98.9%` of BF16 speed) |
| Same-Seed Latent Cosine vs BF16 | `0.971` |
| Reload Consistency Diff | `0.0` |

## Key Notes
- **Low-VRAM Tiered Loading**: Recommended VRAM remains **8 GB (DiT-only) / 16 GB (full pipeline)**. On tighter GPUs, `ComfyUI-WarpBit` (`memory_mode: auto`) automatically switches to double-buffered **pinned-RAM per-layer streaming** (`disk -> pinned RAM once at load -> 2-slot async GPU staging`), preventing OOM with **reduced generation speed**.

## Upstream License Notice
Please comply with the original upstream Z-Image-Turbo model license and the terms listed on the model repository page.
