# SPDX-License-Identifier: Apache-2.0
"""ComfyUI custom_nodes root entrypoint for WarpBit."""

if __package__:
    from .comfyui_warpbit import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:
    from comfyui_warpbit import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
