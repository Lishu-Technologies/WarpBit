# WarpBit Raw Hardware Telemetry Index

All JSON files under `results/` are unmodified raw outputs captured directly on live silicon. Figures in `docs/assets/` are generated reproducibly from these logs via [`docs/assets/make_figures.py`](../docs/assets/make_figures.py).

- **[`v0.9/`](v0.9/README.md)** — WarpBit v0.9 17-model `Qwen2.5-7B-Instruct` external baseline showdown (same-GPU `NVIDIA L4` speeds, P3 falsification, `Tail-Biting ShortChain-16` `+1.398 dB`) + `Nemotron-Cascade-3-30B-A3B` Dual Editions (`114.45 / 58.33 tok/s` L4 52L CUDA Graph).
- **[`v0.7/`](v0.7/README.md)** — WarpBit v0.7 (`Rand-Sign H_128` + `zero-s0` + per-row `sc_row`, `~2.006 b/w` effective) live Blackwell 96 GB telemetry (`GLM-5.3-Flash` 328B single-card 46.76 tok/s, WT2 PPL 5.4342).
- **[`v0.6/`](v0.6/README.md)** — Complete 7-target hardware matrix (NVIDIA Ampere / Ada / Blackwell, AMD RDNA 3 / RDNA 4, Hygon DCU BW), Blackwell 96 GB 3-model telemetry, AMD W7900D 48 GB turbo runs, FLUX.2-dev & Wave-3 MoE evaluations, WarpInf-F2 1M NIAH logs, and mathematical ablation logs.
