"""WarpBit v0.6: Ultra-low-bit register-level CUDA kernels, vLLM plugin, and v6 Paradigm-Breaking Extensions."""

__version__ = "0.6.0"

from warpbit import v6
from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch

__all__ = ["__version__", "detect_checkpoint_format", "install_vllm_patch", "v6"]
