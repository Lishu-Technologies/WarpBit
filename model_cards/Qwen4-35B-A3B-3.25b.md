# Model Card: Qwen4-35B-A3B (`WarpBit 3.25b`)

- **Modality / Architecture**: Text + Vision / Mixture-of-Experts (`35B` total, `3B` active)
- **Format**: Compressed GGUF (`25.20 GiB`) + companion vision tower (`480.10 MiB` `mmproj`)
- **Download**:
  - HuggingFace: https://huggingface.co/Jugan1996/Qwen4-35B-A3B-WarpBit-3.25b-GGUF
  - ModelScope: https://modelscope.cn/models/jugan96/Qwen4-35B-A3B-WarpBit-3.25b-GGUF

## Measured Runtime Profile (NVIDIA L4, 24 GB)

| Metric | Measured Value |
| :--- | :--- |
| File Size | `25.20 GiB` |
| Peak GPU VRAM | `15.74 GiB` (+ `~10.1 GiB` host RAM residency) |
| Decode Throughput (`M=1`, CUDA Graph) | `27.07 tok/s` |
| Prefill Throughput (`2048` tokens) | `1,493.3 tok/s` |
| Silent Fallback Launches | `0` |

## Quality Reference (`lm-evaluation-harness`)

| Benchmark | Split / Sample Size | Measured Score |
| :--- | :--- | :---: |
| GSM8K | Fixed subset (`N=200`) | `92.5%` |
| HumanEval | Full set (`N=164`) | `84.15%` |
| ARC-Challenge | Full set (`N=1,172`) | `59.98%` |
| GPQA-Diamond | Full set (`N=198`) | `41.41%` |
| MMLU-Pro | Fixed subset (`N=420`) | `46.90%` |
| WikiText-2 PPL | Standard evaluation | `7.70` |

## Low-VRAM Tiered Loading Note
- Recommended VRAM remains **16–24 GB** (`15.74 GiB` peak + `~10.1 GiB` host RAM `mmap` PLE). On tighter GPUs, `PLE` stays zero-copy `mmap` and `embed`/`lm_head` can stream from CPU memory (chunked PCIe transfer) at **reduced speed**. Dynamic per-expert hot/cold GPU-RAM swapping for routed MoE experts is planned for the next native runtime release.

## Upstream License Notice
Please comply with the original upstream Qwen model license and the terms listed on the model repository page.
