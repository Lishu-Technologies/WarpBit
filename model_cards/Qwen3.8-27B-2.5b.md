# Model Card: Qwen3.8-27B (`WarpBit 2.5b`)

- **Modality / Architecture**: Text + Vision / Dense (`27B`)
- **Format**: Compressed GGUF (`12.70 GiB`) + aligned companion vision tower (`308.35 MiB` `mmproj`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-2.5b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-2.5b-GGUF

## Measured Runtime Profile (12 GB & 16 GB+ Consumer GPUs)

| Metric | Measured Value |
| :--- | :--- |
| File Size (incl. BF16 vocab & `lm_head`) | `12.70 GiB` (`7.75 GiB` 64L backbone + `2.37 GiB` `token_embd` + `2.37 GiB` `lm_head`) |
| **12 GB Consumer GPU (Desktop-Safe, RTX 3060)** | **`9.96 GiB` peak VRAM** (CPU vocab/head, incl. `mmproj` vision tower + KV; `2.04 GiB` headroom) |
| **12 GB Consumer GPU (Fast Mode, CPU `token_embd`)** | `10.11 GiB` GPU weights (`7.75 GiB` backbone + `2.37 GiB` GPU `lm_head`) |
| **16 GB+ All-VRAM Mode (NVIDIA L4)** | `13.28 GiB` peak VRAM · **`14.76 tok/s`** decode (`68.3%` end-to-end bandwidth) |
| Prefill Throughput (`2048` tokens, L4) | `669.4 tok/s` |
| Silent Fallback Launches | `0` |

## Quality Reference

| Benchmark | Scope | Measured Score |
| :--- | :--- | :---: |
| WikiText-2 PPL | Full test set | `7.86` |
| WikiText-2 PPL | `8 x 2048` window | `6.39` |
| Vision (`mmproj`) E2E VLM | 4-task suite (OCR / chart / count / spatial) | `4/4` exact match vs BF16 (`top1 = 98.96%`) |

## Low-VRAM Tiered Loading Note
- Recommended VRAM remains **12 GB** (CPU vocab/head, `9.96 GiB` peak) / **16 GB+** (all-VRAM, `13.28 GiB` peak). On 12 GB GPUs, `token_embd` and `lm_head` automatically stream from CPU memory (chunked PCIe transfer), saving VRAM at **slightly reduced decode speed** compared to all-VRAM mode.

## Upstream License Notice
Please comply with the original upstream Qwen model license and the terms listed on the model repository page.
