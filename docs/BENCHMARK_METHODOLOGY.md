# Benchmark Methodology & Reproducibility Protocol

All numbers reported in the WarpBit README were collected under strict apples-to-apples controls:

## 1. Hardware & Software Baseline
- **GPU**: Single NVIDIA GeForce RTX 3060 12 GB (`sm_86`, spec peak `360 GB/s`, measured raw DRAM read ceiling `321.2 GB/s`).
- **OS / Environment**: Ubuntu 24.04 (WSL2), PyTorch `2.14.0+cu130`, vLLM `0.34.0`, `FLASH_ATTN` + Triton/FLA GDN + `FULL CUDA Graph`.

## 2. Throughput Benchmark Discipline (`benchmarks/bench_h4_vllm.py`, `benchmarks/bench_t25_27b.py`)
- **Zero Prefix Cache Sharing**: `enable_prefix_caching=False`, with every concurrent request in batch `B` constructed from a distinct prefix seed and rotated token stride so KV blocks are 100% unshared.
- **Same Engine & Flags**: `dtype="half"`, `language_model_only=True`, exact `context_len` (`1K`, `4K`, `16K`), identical decode steps and repeat counts.
- **Full-System Memory Accounting**: Weight VRAM is measured after model load (`torch.cuda.memory_allocated`) including `embed_tokens`, `lm_head`, norms, and rotary caches.

## 3. Perplexity / Quality Evaluation
- Evaluated on a frozen 8,192-token mixed technical & fiction benchmark panel (`panel.json`), strictly disjoint from the `WikiText-2-raw-v1` training calibration set used for `H4-G128-GPTQ` and `T2.5-LDLQ`.
- Both negative log-likelihood (NLL) and Top-1 next-token accuracy are reported alongside unquantized BF16 baselines (`Qwen3.5-9B` and `Qwen3.5-27B`) and `GGUF Q4_K_M`.

## 4. Reproducing on Your Machine
```bash
# 1. Verify kernels & GPU
warpbit doctor

# 2. Layer-level CUDA bandwidth microbenchmarks
python benchmarks/microbench_h4.py
python benchmarks/microbench_t25_b1.py

# 3. End-to-end vLLM smoke tests
warpbit smoke /path/to/Qwen3.5-9B-H4-G128-GPTQ
warpbit smoke /path/to/Qwen3.5-27B-T2p5-LDLQ
```
