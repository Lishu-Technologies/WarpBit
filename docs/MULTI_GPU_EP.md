# WarpBit Multi-GPU Expert Parallelism (`DP × EP`) — Open-Source vs. Commercial Scope

WarpBit v0.7 separates **reproducible open-source consumer/workstation multi-GPU kernels & scheduling** from **proprietary domestic-accelerator commercial backends**:

## 1. Included in This Open-Source Repository (`AGPL-3.0`)
- **Portable Consumer CUDA / AMD HIP Kernel** ([`csrc/warpbit_universal_ep.cu`](../csrc/warpbit_universal_ep.cu)):
  - Compiles natively via `nvcc` (NVIDIA RTX 20/30/40/50, A100/H100) and `hipcc` (AMD RX 7900 / W7900D / MI200/300).
  - Pre-rotated `x_rot_f16` (`launch_wb_randh128_u16_to_f16`) eliminating redundant FWHT-128 passes.
  - Zero warp/wave tail-waste lane allocation (`L_GU=8`, `L_DN=8` or `2` for `ng_i=18`), eliminating up to 43.75% idle lanes.
  - Static-grid CUDA/HIP-Graph-safe expert token grouping with uniform shared-memory pointers and multi-token `T_TILE=4/8` weight reuse (accelerates high-concurrency serving and MTP `K=4..8` verification).
  - Single-kernel fused `mHC` post-mix (`launch_wb_mhc_post_bf16`).
- **Generic PyTorch Multi-GPU `DP × EP` Scheduler** ([`warpbit/v7_ep.py`](../warpbit/v7_ep.py)):
  - Clean `EPTopology` builder (`EP=1, 2, 4, 8`, `DP2×EP4`, `DP4×EP2`).
  - Single-stream graph-safe `WarpBitEPMoELayer` wrapper + exact pure-PyTorch reference fallback.
- **Automated Unit Tests** ([`tests/unit/test_v7_ep_scheduler.py`](../tests/unit/test_v7_ep_scheduler.py)):
  - Run `pytest tests/unit/test_v7_ep_scheduler.py` on CPU or GPU to verify exact `EP=2/4` vs `EP=1` equivalence (`cos > 0.999999`) and lane-alignment math.

## 2. Commercial / Enterprise Edition (Licensed Separately)
Native hardware-tuned backends and trillion-parameter cluster serving pipelines are available under the [WarpBit Commercial License](../COMMERCIAL_LICENSE.md):
- Native low-bit kernels for 6 domestic AI accelerators: **Hygon DCU BW (`gfx936`, 2.3 KB LDS vault auto-tuner)**, **Huawei Ascend 910B2 (Ascend C + ACL Graph)**, **MetaX C550 (MACA)**, **Iluvatar BI-V150 (CoreX)**, **Moore Threads MTT S4000 (MUSA)**, and **Enflame S60 (Triton-GCU)**.
- Trillion-parameter multi-replica co-serving (`DP2×EP4` 1.526T, `DP4×EP2` 1.312T, `1.09T` dual-flagship co-serve) and zero-VRAM CPU Engram (`/dev/shm` mmap) pipelines.
- Pre-compiled evaluation packages available upon request for hardware partners and enterprise teams.
