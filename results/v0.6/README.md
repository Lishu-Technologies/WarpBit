# WarpBit v0.6 Verified Hardware Telemetry & Raw Evidence

This directory stores raw machine-generated JSON telemetry produced by live hardware runs across NVIDIA CUDA, AMD ROCm/HIP, and Hygon DCU platforms. Every file is linked from the top-level [README.md](../../README.md).

| Telemetry File | Platform / ISA | Scope |
| :--- | :--- | :--- |
| [verify_blackwell_g4_96g_3models.json](verify_blackwell_g4_96g_3models.json) | NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`, CUDA 13.0) | Single-card `n=5` CUDA-Graph median/IQR, 16,352-token WT2 PPL (`0` NaN), & H4/MoE micro-telemetry for `Qwen3.5-122B` (`105.06 tok/s`, PPL `7.1861`), `Qwen3.8-Flash-Next 185B` (`77.47 tok/s`, PPL `3.9989`), `GLM-5.3-Flash 328B` (`49.51 tok/s`, PPL `9.1973`) |
| [exp_math_audit_ablation.json](exp_math_audit_ablation.json) | NVIDIA RTX 3060 12 GB (`sm_86`, CUDA 13.0) | 4-experiment math ablation on 10 real BF16 LLM/DiT matrices: `Rand-Sign H_128` vs `F2-Chirp`, per-row vs `g=128` scale, 16-key variance, and unrotated Quest index (`+12.5%` Top-1 recall) |
| [verify_amd_w7900d_turbo_v5.json](verify_amd_w7900d_turbo_v5.json) | AMD Radeon PRO W7900D 48 GB (`gfx1100`, ROCm 7.2) | Turbo-Max v5 single-card live decode (`125B` `38.61 tok/s`, `185B` `25.64 tok/s`, kernel breakdown) |
| [verify_amd_w7900d_2models.json](verify_amd_w7900d_2models.json) | AMD Radeon PRO W7900D 48 GB (`gfx1100`, ROCm 7.2) | Official 16,352-token WikiText-2 PPL (`125B` `7.1762`, `185B` `4.0141`) & live E2E outputs |
| [verify_hygon_dcu_gfx936.json](verify_hygon_dcu_gfx936.json) | Hygon DCU BW 64 GB (`gfx936`, DTK 25.04 / HIP 6.1) | Live kernel parity, `H4-Chirp` bandwidth (`556.2 GB/s`), `WarpInf-F2` 1M NIAH (`5/5`), 125B/185B MoE timing |
| [verify_amd_rdna3_gfx1100.json](verify_amd_rdna3_gfx1100.json) | AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, ROCm 7.2) | `6/6` v6 self-test, `F2-FastReg-v3`, `WarpInf-F2` 1M NIAH (`5/5`), `H4-Chirp` bandwidth |
| [verify_amd_rdna4_gfx1201.json](verify_amd_rdna4_gfx1201.json) | AMD Radeon RX 9070 XT 16 GB (`gfx1201`, ROCm 7.14) | `6/6` v6 self-test, `F2-FastReg-v3`, `WarpInf-F2` 1M NIAH (`5/5`), `H4-Chirp` bandwidth |
| [verify_rtx50_sm120.json](verify_rtx50_sm120.json) | NVIDIA RTX 5070 12 GB (`sm_120`, CUDA 12.8) | Blackwell native `sm_120` `6/6` v6 self-test, `WarpInf-F2` 1M NIAH (`5/5`), `H4-Chirp` |
| [verify_24gb_h4_rtx4090.json](verify_24gb_h4_rtx4090.json) | NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 12.8) | Live `FLUX.2-dev-WarpBit-H4` & `MiniMax-H3-Image-WarpBit-H4` latency, VRAM & BF16 cosine |
| [verify_24gb_h4_rtx4090_part2.json](verify_24gb_h4_rtx4090_part2.json) | NVIDIA RTX 4090 24 GB (`sm_89`, CUDA 12.8) | Live `LTX-2.5-22B-WarpBit-H4` & `Wan2.2-I2V-A14B-WarpBit-H4` latency, VRAM & BF16 cosine |
| [verify_flux2_dev_rtx3060.json](verify_flux2_dev_rtx3060.json) | NVIDIA RTX 3060 12 GB (`sm_86`, CUDA 13.0) | Live `FLUX.2-dev-WarpBit-T2.5` (`11.35 s/pass`, `10.77 GiB` peak, `56/56` Sage, `cos 0.999481`) |
| [verify_warpinf_f2_infinite.json](verify_warpinf_f2_infinite.json) | NVIDIA RTX 3060 12 GB (`sm_86`, CUDA 13.0) | `WarpInf-F2 v2` strict `alpha=1.0` synthetic 1M NIAH (`5/5`), rank-quantile miss-rate probe (`1.0` vs `0.75`), hot/cold tier-invariant determinism |
| [eval_wave3_moes.json](eval_wave3_moes.json) | NVIDIA RTX 3060 12 GB (`sm_86`, CUDA 13.0) | `Qwen3-Coder-30B-A3B-WarpBit-T1.5` & `GLM-4.7-Flash-WarpBit-T1.5` live Python `pass@1` & speed |
| [hbm_sweetspot_probe_results.json](hbm_sweetspot_probe_results.json) | NVIDIA A100-SXM4-40GB (`sm_80`, CUDA 13.0) | Forward SwiGLU sensitivity sweep across `1.00b`–`H4` for `Qwen3.5-122B`, `Qwen3.8-Flash-Next 185B`, `GLM-5.3-Flash 328B` |
| [probe_ultralarge_ds_glm.json](probe_ultralarge_ds_glm.json) | AMD W7900D 48 GB (`gfx1100`, ROCm 7.2) | Forward SwiGLU sensitivity sweep for `DeepSeek-V4.1-Flash-1214` (`~763B`) & `GLM-5.3` (`~753B`) |
