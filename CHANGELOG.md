# Changelog

All notable changes to WarpBit are documented in this file.

## [0.8.0] - 2026-12-18

### Added
- **WarpBit v0.8 Full-Stack (`Rand-Sign H_128` + `ShortChain-16` + `Zero-Data Outlier Guard`)**:
  - **Single-Pass `Rand-Sign H_128` Rotation** (replaces legacy 2× FWHT `F2-Chirp` across `quant/quantize_v8.py`, `warpbit/vllm_plugin.py`, and `warpbit/v8_engine.py`, 2× faster rotation & 128/128 full-support orthogonal dispersion).
  - **`ShortChain-16` Independent 32-Weight Trellis Kernels** (`csrc/f2_256s_dualpipe.cu` -> `libwarpbit_256s.so`): 16-step independent short chains with `zero-s0`, ZERO cross-lane `WB_SHFL_UP_32` dependencies, 256-state 16 KB SMEM/LDS codebook, and single `per-row sc_row` (`2.004 b/w` base / `2.16 b/w` all-in with 1% Outlier Guard; `1.05×–1.15×` faster on RTX 3060, `cos = 0.9999998`).
  - **Standalone Zero-JIT Outlier Guard Library** (`csrc/v08_outlier_guard.cu` -> `libwarpbit_v08.so`, wired into `csrc/build.sh`, `csrc/build_hip.sh`, `warpbit/kernels.py::get_v08_lib()`, and `warpbit doctor`):
    - `launch_v08_copy_and_mask_u16`: 1 µs GPU-native salient-column zeroing **before** `Rand-Sign H_128`, algebraically eliminating 100% of $\Delta W_{\text{sal}} x_{\text{sal}}$ outlier leakage.
    - `launch_v08_outlier_residual_fp16/bf16` & `launch_v08_moe_outlier_residual_fp16/bf16`: 1-launch fused gather-GEMV residual (`9.15 µs` dense `[4096,4096]` 1% / `10.48 µs` 8-expert 3D MoE on RTX 3060, CUDA/HIP Graph safe).
  - **RMSNorm-Aware Zero-Data Salient Column Selection** (`warpbit/v8_outlier_guard.py`, `quant/quantize_v8.py`): `1 / ||W_{:,j}||_2^2` + `gamma_j^2 / ||W_{:,j}||_2^2` on `qkv_proj` (boosting Oracle Top-1% outlier hit rate from `38.8%` to `55.5%`).
  - **Drop-In Inference & Standalone Engine**:
    - `warpbit/vllm_plugin.py`: Auto-detects `warpbit_v8_shortchain16` (100% backwards-compatible with v0.6/v0.7 checkpoints).
    - `warpbit/v8_engine.py`: Zero-vLLM standalone Pure-FP16 CUDA-Graph + Online Flash-Decode GQA + Fused RMSNorm/SwiGLU/RoPE engine.
  - **GPU-Native Fused Top-K MoE 256S & Online Flash-Decode GQA Kernels**:
    - Added `launch_f2_256s_2p5_moe_b1` + fused GeGLU/SwiGLU-Pad + weighted reduce to `csrc/f2_256s_dualpipe.cu` (`15.6×` faster B=1 MoE on RTX 3060, `0.103 ms/layer`).
    - Added `launch_gqa_decode_b1_bf16/fp16`, `launch_rmsnorm_fp16`, `launch_residual_rmsnorm_fp16`, `launch_swiglu_fp16`, `launch_qkv_bias_rope_kv_write_fp16` to `csrc/h4_kernels.cu`.
  - **Volta (`sm_70` / V100) & Turing (`sm_75`) Software-BF16 Compatibility** in `csrc/warpbit_compat.h`.
  - **Reproducible End-to-End Benchmark** (`tests/verify_v08_end2end.py`, `results/v0.8/rtx3060_v08_e2e_benchmark.json`): On `Qwen2.5-1.5B-Instruct` (all 28 layers, 0 H4 layers, official `wikitext-2-raw-v1_test`), v0.8 cuts ShortChain-16 2.00b PPL by **`-73.65%`** (`523.07 -> 137.81` at **`2.166 b/w`** and **`170.5 tok/s`** CUDA Graph), reaches **`PPL = 28.23`** at `2.666 b/w` (`159.1 tok/s` graph / `178.6 tok/s` decode), and passes live `vLLM 0.34` drop-in serving.

## [0.7.2] - 2026-12-17

### Added
- **Agent-First One-Shot CLI (`warpbit run`)**: Execute prompts directly from the command line or via stdin pipes (`--json`, `--system`, `--max-tokens`, `--temperature`, `--auto-pull`, `--dry-run`) without writing Python loader scripts.
- **Machine-Readable Diagnostics (`warpbit doctor --json`)**: Emits full structured GPU/backend/kernel JSON plus VRAM-aware `recommended_models` auto-matched against the 29-checkpoint catalog.
- **Ergonomic OpenAI Server Defaults (`warpbit serve`)**: First-class `--host`, `--port`, `--served-model-name`, `--max-model-len`, `--api-key`, `--print-cmd`, and instant ready-to-paste `curl` endpoint banner on startup.
- **Clarified Dual-License Tier Matrix (`COMMERCIAL_LICENSE.md`, `README.md`, `README_zh.md`)**: Explicit Free Community (`AGPL-3.0`) vs. Commercial / Hosted API / 6 Domestic Silicon Native Pack / Vault SDK boundaries.

## [0.7.1] - 2026-12-17

### Added
- **Third-Party Hardware Backend Plugin ABI** (`warpbit/backends.py`): `WarpBitBackend` ABC, `BackendCapabilities`, `register_backend()`, `WARPBIT_BACKEND` override, and automatic Python entry-point discovery (`[project.entry-points."warpbit.backends"]`) for external accelerator & commercial plugins.
- **Official Model Catalog & Dual-Hub CLI** (`warpbit/catalog.py`, `warpbit/cli.py`): `warpbit models`, `warpbit pull <alias> --source ms|hf`, `warpbit backends`, `warpbit serve <alias> --auto-pull`, and `libwarpbit_ep.so` detection in `warpbit doctor`.
- **Developer Deployment & Ecosystem Guide**: `docker/Dockerfile.cuda`, `docker/Dockerfile.rocm`, `docker/docker-compose.yml`, and `docs/INTEGRATIONS.md` (OpenAI SDK, LangChain, Dify, Open WebUI, and custom backend plugin SDK).
- **Pure-CPU Unit Tests** (`tests/unit/test_backends_and_cli.py`) verifying backend plugin priority/override, all 29 catalog entries, and CLI JSON outputs.

## [0.7.0] - 2026-12-17

### Added
- **Portable Multi-GPU `DP x EP` Kernel & Scheduler** (`csrc/warpbit_universal_ep.cu` -> `libwarpbit_ep.so`, `warpbit/v7_ep.py`, `tests/unit/test_v7_ep_scheduler.py`, `docs/MULTI_GPU_EP.md`):
  - Single-pass `Rand-Sign H_128` pre-rotation (`launch_wb_randh128_u16_to_f16`).
  - Zero warp/wave tail-waste lane allocation (`L_GU=8`, `L_DN=8` or `2` for `ng_i=18`).
  - Static-grid CUDA/HIP-Graph-safe expert token grouping with `T_TILE=4/8` weight reuse and fused `mHC` post-mix.
  - Pure-CPU/GPU unit test suite (`10/10` passing) verifying exact `EP=2/4` vs `EP=1` sharding equivalence (`cos > 0.999999`).
- **WarpBit v0.7 Ultra-Lean 2.0-Bit Checkpoints**:
  - `GLM-5.3-Flash-WarpBit-v0.7-T2.0` (328B -> 76.37 GiB loaded, single 96 GB GPU 46.76 tok/s, WT2 PPL 5.4342 — `-40.9%` vs v0.6 T1.5).
  - `DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0` (763B -> 134.80 GiB GPU + 97.28 GiB zero-VRAM CPU-Engram, WT2 PPL 4.5309).
- **Documentation, Reproducible Figures & Community Files**:
  - Reproducible JSON-driven figure script (`docs/assets/make_figures.py`) generating dark/light `hero_v07_*.png` and `social_preview_v07.png`.
  - Modular docs (`docs/MODEL_ZOO.md`, `docs/HARDWARE.md`, `README_zh.md`, `CONTRIBUTING.md`, `SECURITY.md`, issue templates).
- **Cross-Platform Commercial Verification Telemetry**:
  - Single-node 8x Hygon DCU BW trillion-parameter runs (`DP2xEP4` 1.526T at 212.73 tok/s, `DP4xEP2` 1.312T at 247.21 tok/s, `1.091T` co-serve) and 6 domestic accelerators + RTX 5090 native verification (`Qwen3-8B` cross-chip PPL delta `< 0.003`).

### Fixed
- Pinned `ruff==0.6.9` in `.github/workflows/ci.yml` and added explicit `[tool.ruff.lint] select` in `pyproject.toml` so CI passes cleanly across Python 3.10 and 3.12.
- Replaced legacy v0.2 hero graphic (`docs/assets/warpbit_benchmark_en.png`) with data-driven v0.7 telemetry figures.
- Harmonized effective bitrate notation, Quest-style routing terminology, bounded Tier-1 VRAM phrasing, and MTP greedy-equivalence wording across README and docs.

## [0.6.0] - 2026-12-16
- Initial v0.6 open-core release: Three Hardware-Matched Aces (`H4`, `256S Dual-Pipe`, `1024S F2-FastReg-v3`), `WarpInf-F2` tiered KV cache, `WarpBit-DiT` Full-Turbo + pure-Triton `WarpBit-SageAttention`, AMD ROCm/HIP compatibility layer (`csrc/warpbit_compat.h`), and 28 pre-quantized checkpoints.
