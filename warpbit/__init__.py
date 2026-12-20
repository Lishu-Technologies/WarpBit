"""WarpBit v0.9: Zero-external-data ultra-low-bit CUDA, AMD ROCm/HIP & Hygon DCU kernels, VaultKey v2 AEAD, Hybrid Mamba-2+MoE engine, and plugin SDK."""

__version__ = "0.9.0"

from warpbit import backends, catalog, v6, v7_ep, v8_outlier_guard, vault_v2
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
    "vault_v2",
]
