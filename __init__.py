"""Root ComfyUI entrypoint shim so `Lishu-Technologies/WarpBit` can be cloned directly
into `ComfyUI/custom_nodes/WarpBit` without breaking standard `pip install -e .`.
"""

try:
    from .comfyui_warpbit.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except Exception:
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
