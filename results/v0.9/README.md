# WarpBit v0.9 Raw Verification Logs

Unmodified machine-generated JSON benchmark logs backing all WarpBit v0.9 claims:

- [`bench_v9_qwen25_7b_external_showdown.json`](./bench_v9_qwen25_7b_external_showdown.json): 17-model `Qwen/Qwen2.5-7B-Instruct` external baseline showdown (BF16, WarpBit H4-v0.9 / 2.5b / 2.29b / v0.8, EXL2 2.00–4.25bpw, GGUF `i1-IQ2_M/XS/XXS`, official `AWQ-4bit`, `GPTQ 2/3-bit`) with same-GPU `NVIDIA L4` `B=1` speeds, P3 homologous-delta falsification, and `Tail-Biting ShortChain-16` WAVA-3 (`+1.398 dB`).
- [`bench_nemotron_v9_merged.json`](./bench_nemotron_v9_merged.json): `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` Dual Editions (`12G T2.5` & `24G H4`) full 6-benchmark evaluation + `NVIDIA L4` 52-layer CUDA-Graph `B=1` decode throughput (`114.45 tok/s` / `58.33 tok/s`, `20/20` bit-exact token parity).
