# Changelog

All notable changes to WarpBit are documented in this file.

## [0.9.0] - 2026-12-20

### Added
- **Single-Source Multi-GPU Fused Hybrid Mamba-2 + NoPE GQA + Top-K MoE Runtime (`csrc/nemotron_fast_kernels.cu` -> `libwarpbit_nemotron.so`, `warpbit/nemotron_h_engine.py`, `examples/run_nemotron_cascade_30b.py`)**:
  - Built 100% on `csrc/warpbit_compat.h` (dynamic SM/CU auto-scaling, portable warp/wave shuffles, software BF16 on `sm_75`): cross-compile verified across NVIDIA CUDA `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, and wired into both `csrc/build.sh` (9 libraries) and `csrc/build_hip.sh` (AMD ROCm/HIP `gfx1100–gfx942` & Hygon DCU `gfx926/928/936`).
  - **Zero `mamba-ssm` / `causal-conv1d` C++ compilation**: fused `launch_mamba2_step_fused_bf16` (~24–25 µs/layer, `cos = 1.000000`), fused 128-expert router (`launch_nemotron_router_topk_bf16`), static-KV NoPE GQA (`launch_gqa_nope_decode_b1_bf16`), and branchless Marlin `hfma2` H4 MoE (`launch_h4_moe_b1_fp16`) captured in a single 52-layer `torch.cuda.CUDAGraph`.
  - **Automatic Upstream `modeling_nemotron_h.py` Fixes**: patches 4 upstream bugs in NVIDIA's pure-PyTorch fallback (`rmsnorm_fn` hard import, 8 GiB 6D broadcast & `B.repeat()` -> `repeat_interleave()`, `HybridMambaAttentionDynamicCache` `.device` list bug, and missing `past_key_value` forwarding in attention blocks).
  - **Multi-Tier MoE Kernel Compatibility (`2.00b`, `2.50b`, `H4 4.125b`)**: added `launch_f2_256s_2b_moe_b1` to `csrc/f2_256s_dualpipe.cu` + `WarpBit256SMoE` / `NemotronFastGraphDecoder` dispatch across all three MoE bitrates.
  - **Nemotron-Cascade-3-30B-A3B Dual Editions (31 Official Checkpoints Total)**:
    - `Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5` (12 GB Consumer): `10.72 GiB` disk, `10.899 GiB` peak graph VRAM, **`114.45 tok/s`** (`112.50` sustained, `8.70×` over un-graphed fallback, `20/20` bit-exact parity) on `NVIDIA L4`, `WT2=12.0153`, `GSM8K-30=90.0% (27/30)`.
    - `Nemotron-Cascade-3-30B-A3B-WarpBit-H4` (24 GB Flagship): `17.48 GiB` disk, `17.726 GiB` peak graph VRAM, **`58.33 tok/s`** (`57.96` sustained, `69.2%` L4 HBM, `20/20` bit-exact parity), `WT2=9.2635`, `ARC-E=78.40%`, `MMLU=53.86%`.
- **VaultKey v2 Cryptographic Weight Protection (`warpbit/vault_v2.py`, `csrc/h4_kernels.cu`, `warpbit/v8_engine.py`, `warpbit/nemotron_h_engine.py`)**:
  - `scrypt` (`N=2^15`) + `HKDF-SHA256` per-matrix domain separation deriving independent 128-bit Rademacher rotation masks (`launch_h4_randh128_keyed_fp16/bf16`, key-by-value register args, `+1.53 µs` / `<1%` decode overhead).
  - 4 MiB chunked `ChaCha20-Poly1305` `.wbv2` AEAD weight containers with full 40-byte header bound into AAD + strict AEAD downgrade rejection when `vault_v2_aead` manifest mode is active.
- **L2-D1-001 Anisotropic Cone-Decentered Zero-Copy Q4 Embeddings (`csrc/h4_kernels.cu::launch_h4_embed_decentered_fp16`, `WarpBitConeEmbed`)**:
  - Subtracts vocabulary mean `cone_mu` prior to Q4 packing and fuses `cone_mu` re-addition in the zero-copy pinned-host lookup kernel (`19.71 dB` SQNR at `0.00 GiB` GPU VRAM).
- **17-Model Qwen2.5-7B-Instruct External Baseline Showdown & Rigorous Ablations (`results/v0.9/`)**:
  - **Self-Generated BlockLDLQ + KL-FT (Zero External Calibration Data)**: On `Qwen2.5-7B-Instruct`, `WarpBit H4-v0.9` (`3.60 GiB`, `58.7 tok/s` L4, `Avg-5 83.18%`) and `WarpBit v0.9 2.5b` (`2.61 GiB`, `65.1 tok/s` L4, `Avg-5 82.50%`) achieve statistical parity with native BF16 (`82.49%`, `ARC N=500 / MMLU N=570 / HellaSwag N=300 / GSM8K N=100`), outperforming larger `EXL2 4.25bpw` (`4.82 GiB`, `80.99%`) and official `AWQ-4bit` (`5.19 GiB`, `80.97%`).
  - **Pareto Tradeoff vs GGUF `imatrix` (TASA 2026 *Perplexity Illusion*)**: At `~2.6 GiB`, `WarpBit v0.9 2.5b` trades ~5% L4 `B=1` speed (`65.1 vs 68.7 tok/s`) and ~0.7 PPL (`8.78 vs 8.06`) for `+4.63 pt` higher Avg-4 reasoning (`86.80% vs 82.17%`) with zero external calibration data.
  - **Domestic Accelerator Breakthrough (`Tail-Biting ShortChain-16`, WAVA-3)**: Circular `s_start == s_end` Viterbi recovers **`+1.398 dB`** (`10.326 -> 11.724 dB`) at 0 extra storage bits while keeping 16-step independent chains SRAM-friendly.
  - **Honest Falsification**: Documented that P3 homologous-delta shrinkage priors (`forward` & `inverse`) underperform simple isotropic identity ridge shrinkage (`3.008%` vs `4.695%–6.680%` held-out NMSE) and formally archived P3.

### Fixed
- Upgraded `_prefill_linear_h4` in `warpbit/v8_engine.py` to chunked tiled decode + cuBLAS (~20× faster H4 prefill with zero extra VRAM).
- Made `tests/unit/test_nemotron_h_moe_parity.py` 100% self-contained across `H4 / 2.50b / 2.00b` tiers with zero private quantizer imports; updated `warpbit/cli.py` and `warpbit/catalog.py` for 9 kernel libs and 31 official checkpoints.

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
