"""WarpBit-DiT: Universal Zero-LUT Register-Level CUDA Quantization Engine for Video & Image DiTs.

Supports Wan2.2 (A14B MoE), Wan2.1 (14B / 1.3B), HunyuanVideo, LTX-Video, FLUX, and CogVideoX
across both Diffusers and ComfyUI.
"""

from .linear import (
    WarpBitH4DiTLinear,
    WarpBitT25DiTLinear,
    WarpBitT25_1024SDiTLinear,
    clear_dit_scratch,
    clear_dit_warm_cache,
    enable_dit_warm_cache,
)
from .loader import load_warpbit_dit_into_module, patch_dit_module_from_safetensors

__all__ = [
    "WarpBitH4DiTLinear",
    "WarpBitT25DiTLinear",
    "WarpBitT25_1024SDiTLinear",
    "clear_dit_scratch",
    "clear_dit_warm_cache",
    "enable_dit_warm_cache",
    "load_warpbit_dit_into_module",
    "patch_dit_module_from_safetensors",
]
