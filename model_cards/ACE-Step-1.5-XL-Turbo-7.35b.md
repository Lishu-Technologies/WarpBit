# Model Card: ACE-Step 1.5 XL Turbo (`WarpBit 7.35b`)

- **Modality / Architecture**: Audio Generation / DiT
- **Format**: Single-file compressed GGUF (`3.67 GiB`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/ACE-Step-1.5-XL-Turbo-WarpBit-7.35b-GGUF
- **ComfyUI 1-Click Support**: Clone this repository into `ComfyUI/custom_nodes/ComfyUI-WarpBit` and load via `UNETLoader` (`acestep_v1.5_xl_turbo_bf16.safetensors`) + `WarpBitACEStepPatcher` (Windows `.dll` & Linux `.so` auto-downloaded on first run).

## Measured Runtime Profile (NVIDIA L4, 24 GB)

| Metric | Measured Value |
| :--- | :--- |
| File Size | `3.67 GiB` |
| Peak GPU VRAM | `3.70 GiB` (`-52.6%` vs BF16) |
| `20s` Stereo Audio (8 steps) | `111.9 ms/step` (`0.90s` total, `78.4%` of BF16 speed) |
| Same-Seed Latent Cosine vs BF16 | `0.978` |
| Reload Consistency Diff | `0.0` |

## Key Notes
- **Low-VRAM Tiered Loading**: Recommended VRAM remains **6–8 GB**. On tighter GPUs, `ComfyUI-WarpBit` (`memory_mode: auto`) automatically switches to double-buffered **pinned-RAM per-layer streaming** (`disk -> pinned RAM once at load -> 2-slot async GPU staging`), preventing OOM with **reduced generation speed**.

## Upstream License Notice
Please comply with the original upstream ACE-Step model license and the terms listed on the model repository page.
