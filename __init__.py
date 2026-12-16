"""Root ComfyUI entrypoint shim so `Lishu-Technologies/WarpBit` can be cloned directly
into `ComfyUI/custom_nodes/WarpBit` without breaking standard `pip install -e .`.
"""

import logging

try:
    from .comfyui_warpbit.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except Exception:
    logging.getLogger("warpbit.comfyui").warning(
        "Failed to import ComfyUI-WarpBit nodes; custom nodes disabled.", exc_info=True
    )
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
