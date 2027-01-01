# Model Card: Qwen3.8-27B (`WarpBit T-2.5b`)

- **Modality / Architecture**: Text / Dense (`27B`)
- **Format**: Single-file compressed GGUF (`12.70 GiB`)
- **Download**:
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

## Upstream License Notice
Please comply with the original upstream Qwen model license and the terms listed on the model repository page.
