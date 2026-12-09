"""ComfyUI-WarpBit: Native 4.125-bit (H4) & 2.625-bit (T2.5) Zero-LUT CUDA DiT Loader for ComfyUI.

Drop this folder into `ComfyUI/custom_nodes/ComfyUI-WarpBit` to run Wan2.2-A14B (27B MoE),
Wan2.1-14B, HunyuanVideo, LTX-Video, and FLUX directly on 8GB-12GB consumer GPUs with zero CPU offload.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
