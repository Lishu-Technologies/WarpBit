# Model Card: Qwen3.8-27B (`WarpBit T-2.5b`)

- **Modality / Architecture**: Text + Vision / Dense (`27B`)
- **Format**: Compressed GGUF (`12.70 GiB`) + aligned companion vision tower `mmproj-Qwen3.8-27B-WarpBit-H-5.5b.gguf` (`308.35 MiB`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/Qwen3.8-27B-WarpBit-T-2.5b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/Qwen3.8-27B-WarpBit-v6

## Measured Runtime Profile (NVIDIA L4, 24 GB)

| Metric | Measured Value |
| :--- | :--- |
| File Size | `12.70 GiB` |
| Peak GPU VRAM | `13.28 GiB` (fits 16 GB consumer GPUs) |
| Decode Throughput (`M=1`, CUDA Graph) | `14.76 tok/s` (`68.3%` end-to-end bandwidth) |
| Prefill Throughput (`2048` tokens) | `669.4 tok/s` |
| Silent Fallback Launches | `0` |

## Quality Reference

| Benchmark | Scope | Measured Score |
| :--- | :--- | :---: |
| WikiText-2 PPL | Full test set | `7.86` |
| WikiText-2 PPL | `8 x 2048` window | `6.39` |
| Vision (`mmproj`) E2E VLM | 4-task suite (OCR / chart / count / spatial) | `4/4` exact match vs BF16 (`top1 = 98.96%`) |

## Upstream License Notice
Please comply with the original upstream Qwen model license and the terms listed on the model repository page.
