"""WarpBit v0.8: Data-free ultra-low-bit CUDA & AMD ROCm/HIP kernels, Zero-Data Outlier Guard, multi-GPU EP, and plugin SDK."""

__version__ = "0.8.0"

from warpbit import backends, catalog, v6, v7_ep, v8_outlier_guard
from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch

__all__ = [
    "__version__",
    "backends",
    "catalog",
    "detect_checkpoint_format",
    "install_vllm_patch",
    "v6",
    "v7_ep",
    "v8_outlier_guard",
]
