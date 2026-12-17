"""WarpBit v0.7: Data-free ultra-low-bit CUDA & AMD ROCm/HIP kernels, multi-GPU EP, and plugin SDK."""

__version__ = "0.7.1"

from warpbit import backends, catalog, v6, v7_ep
from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch

__all__ = [
    "__version__",
    "backends",
    "catalog",
    "detect_checkpoint_format",
    "install_vllm_patch",
    "v6",
    "v7_ep",
]
