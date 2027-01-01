# Consumer GPU Hardware Support Matrix

All figures below were measured on real silicon using the standalone C-ABI verification harness against the corresponding prebuilt native release library, with `2x` L2 cache flush before each timed kernel and `wb_op_selftest() == 0`.

## Release Binaries (Windows x64 & Linux / WSL2)

| Platform | Vendor | Release Binary | Embedded Targets | Runtime Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **Windows x64** | **NVIDIA** (RTX 20 / 30 / 40 / 50) | `warpbit_consumer_cuda_win64.dll` | `sm_75 + sm_86 + sm_89 + sm_120` (+ PTX) | `cublasLt64_12.dll` (bundled in PyTorch `cu12.x` / CUDA 12.x) |
| **Windows x64** | **AMD** (RX 7000 / 9000) | `warpbit_consumer_hip_win64.dll` | `gfx1100 + gfx1201` | `amdhip64_6.dll`, `hipblas.dll` (AMD HIP SDK 6.4+ / PyTorch ROCm) |
| **Linux / WSL2** | **NVIDIA** (RTX 20 / 30 / 40 / 50) | `libwarpbit_consumer_sm_{75,86,89,120}.so` | Per-architecture native binary | CUDA 12.x (`libcublasLt.so.12`) |
| **Linux / WSL2** | **AMD** (RX 7000 / 9000) | `libwarpbit_consumer_gfx{1100,1201}.so` | Per-architecture native binary | ROCm 7.2+ (`libamdhip64.so`, `libhipblas.so`) |

> **Verification scope**: All 6 Linux `.so` libraries were compiled and verified on real silicon (`wb_op_selftest() == 0` + bandwidth benchmarks below). `warpbit_consumer_cuda_win64.dll` was compiled with CUDA 12.8.1 (`0` register spills across all 4 targets, 17/17 C-ABI exports) and verified live on native Windows RTX 3060 (`wb_op_selftest() == 0`). `warpbit_consumer_hip_win64.dll` was compiled from the exact same kernel source with AMD HIP SDK 6.4 (`gfx1100 + gfx1201`, 17/17 C-ABI exports verified via `dumpbin`); its kernel logic was real-silicon verified on RX 7900 XTX & RX 9070 XT under Linux ROCm 7.2.

## Summary Matrix

| Verified GPU | Architecture | Backend / Toolchain | Native Dtype | Warm STREAM | H4–H8 Dequant (`13824x5120`) | T20 / T3B2 Dequant (`13824x5120`) | H8 GEMV (`15360x5120`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA GeForce RTX 2080 Ti** (11 GB) | `sm_75` | CUDA 12.8 | FP16 | `543.39 GB/s` | `477.97–490.57 GB/s` (`88.0%–92.5%`) | `418.87` (`79.0%`) / `338.74 GB/s` (`63.8%`) | `292.16 GB/s` (`54.9%`, FP16) |
| **NVIDIA GeForce RTX 3060** (12 GB) | `sm_86` | CUDA 12.8 | FP16 + BF16 | `333.73 GB/s` | `326.56–329.13 GB/s` (`97.9%–98.6%`) | `300.46` (`90.0%`) / `234.82 GB/s` (`70.4%`) | `231.93 GB/s` (`69.5%`, FP16) |
| **NVIDIA GeForce RTX 4090** (24 GB) | `sm_89` | CUDA 12.8 | FP16 + BF16 | `913.39 GB/s` | `852.11–860.49 GB/s` (`91.3%–94.2%`) | `858.69` (`93.9%`) / `850.15 GB/s` (`92.9%`) | `716.14 GB/s` (`78.4%`, FP16/BF16) |
| **NVIDIA GeForce RTX 5090** (32 GB) | `sm_120` | CUDA 12.8 | FP16 + BF16 | `1,460–1,481 GB/s` | `1,378.0–1,425.5 GB/s` (`93.1%–108.8%`) | `1,150.7` (`78.7%`) / `1,140.9 GB/s` (`80.7%`) | `1,121.24 GB/s` (`77.0%`, FP16) |
| **AMD Radeon RX 7900 XTX** (24 GB) | `gfx1100` | ROCm 7.2 | FP16 + BF16 | `~834 GB/s` | `606.49–648.78 GB/s` (`72.5%–77.7%`) | `294.64` (`35.4%`) / `489.05 GB/s` (`58.8%`, FP16) | `545.67 GB/s` (`65.2%`); H4 GEMV `691.84 GB/s` (`83.0%`) |
| **AMD Radeon RX 9070 XT** (16 GB) | `gfx1201` | ROCm 7.2 | FP16 + BF16 | `616.44 GB/s` | `531.15–549.46 GB/s` (`86.2%–89.5%`) | `293.22` (`47.8%`) / `357.22 GB/s` (`58.0%`, FP16) | `356.27 GB/s` (`57.8%`, FP16) |

## Architecture Notes

- **NVIDIA Turing (`sm_75`, RTX 20 Series)**: Hardware BF16 is not present on Turing; `has_bf16` automatically resolves to `false` and dispatches all execution through native FP16 Tensor Cores.
- **NVIDIA Blackwell (`sm_120`, RTX 50 Series)**: On H8 single-token GEMV (`15360x5120`), FP16 achieved `1,121.24 GB/s` (`77.0%` STREAM) compared to `581.71 GB/s` (`44.9%`) in BF16; FP16 is recommended as the default consumer decode dtype on RTX 50-series cards.
- **AMD ROCm (`gfx1100` / `gfx1201`)**: Verified on ROCm 7.2 (including WSL2 DXG environments when `/opt/rocm/lib` is appended after host WSL runtime libraries in `LD_LIBRARY_PATH`).
- **Compiler Register Verification**: All 4 NVIDIA targets (`sm_75`, `sm_86`, `sm_89`, `sm_120`) were verified at `0` register spills across all 162 compiled kernels via `-Xptxas -v`.
