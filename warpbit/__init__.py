"""WarpBit: Ultra-low-bit register-level CUDA kernels and vLLM inference plugin."""

__version__ = "0.1.0"

from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch

__all__ = ["__version__", "detect_checkpoint_format", "install_vllm_patch"]
