"""ComfyUI custom nodes for loading WarpBit-DiT (H4 4.125-bit & T2.5 2.625-bit) models.

Works 100% out-of-the-box on BOTH Windows ComfyUI (e.g., 秋叶整合包, zero compiler needed!)
and Linux/WSL2 ComfyUI (automatically using native CUDA .so kernels when compiled).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

# Allow standalone self-contained ComfyUI-WarpBit folder (no pip install needed!)
_THIS_DIR = Path(__file__).resolve().parent
if (_THIS_DIR / "warpbit").exists() and str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
elif (_THIS_DIR.parent / "warpbit").exists() and str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from warpbit.dit.loader import patch_dit_module_from_safetensors

DIFFUSERS_TO_WAN_COMFY_RULES = (
    ("condition_embedder.time_embedder.linear_1", "time_embedding.0"),
    ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
    ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
    ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
    ("condition_embedder.time_proj", "time_projection.1"),
    ("attn2", "cross_attn"),
    ("attn1", "self_attn"),
    (".to_out.0.", ".o."),
    (".to_q.", ".q."),
    (".to_k.", ".k."),
    (".to_v.", ".v."),
    (".add_k_proj.", ".k_img."),
    (".add_v_proj.", ".v_img."),
    (".norm_added_k.", ".norm_k_img."),
    ("ffn.net.0.proj", "ffn.0"),
    ("ffn.net.2", "ffn.2"),
    ("proj_out", "head.head"),
    ("norm2", "norm__tmp"),
    ("norm3", "norm2"),
    ("norm__tmp", "norm3"),
)


def _discover_warpbit_dirs() -> list[str]:
    """Auto-scan ComfyUI/models/diffusion_models & unet for folders containing warpbit_dit_meta.json."""
    found: list[str] = []
    try:
        import folder_paths
        roots = []
        for cat in ("diffusion_models", "unet"):
            try:
                roots.extend(folder_paths.get_folder_paths(cat))
            except Exception:
                pass
        for r in roots:
            rp = Path(r)
            if not rp.exists():
                continue
            for meta in rp.rglob("warpbit_dit_meta.json"):
                rel = str(meta.parent.relative_to(rp)).replace("\\", "/")
                if rel not in found:
                    found.append(rel)
    except Exception:
        pass
    return sorted(found) if found else ["(请把WarpBit模型文件夹放进 models/diffusion_models 后刷新)"]


def _resolve_model_dir(model_name: str, custom_path: str) -> Path:
    if custom_path and custom_path.strip():
        return Path(custom_path.strip().strip('"').strip("'"))
    try:
        import folder_paths
        for cat in ("diffusion_models", "unet"):
            for r in folder_paths.get_folder_paths(cat):
                cand = Path(r) / model_name
                if (cand / "warpbit_dit_meta.json").exists():
                    return cand
    except Exception:
        pass
    return Path(model_name)


def _build_wan_comfy_remap(weight_map: dict[str, str]) -> dict[str, str]:
    remap = {}
    for k in weight_map:
        nk = k
        if nk == "scale_shift_table":
            nk = "head.modulation"
        else:
            for old, new in DIFFUSERS_TO_WAN_COMFY_RULES:
                nk = nk.replace(old, new)
            nk = nk.replace(".scale_shift_table", ".modulation")
        remap[k] = nk
        for suf in (".h4_qt", ".h4_s", ".t25_u4", ".t25_u1", ".t25_s", ".bias"):
            if k.endswith(suf):
                remap[k[: -len(suf)]] = nk[: -len(suf)]
    return remap


class WarpBitDiTLoader:
    """One-click WarpBit DiT Loader for ComfyUI (Wan2.2 27B MoE / Wan2.1 14B on 8-12GB GPUs)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "warpbit_model": (_discover_warpbit_dirs(),),
                "architecture": (["wan22_a14b", "wan21_14b", "auto"],),
                "compute_dtype": (["bfloat16", "float16"],),
            },
            "optional": {
                "custom_dir_override": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_warpbit_dit"
    CATEGORY = "WarpBit/DiT"

    def load_warpbit_dit(
        self,
        warpbit_model: str,
        architecture: str,
        compute_dtype: str,
        custom_dir_override: str = "",
    ):
        import comfy.model_detection
        import comfy.model_management
        import comfy.model_patcher

        ckpt_dir = _resolve_model_dir(warpbit_model, custom_dir_override)
        meta_path = ckpt_dir / "warpbit_dit_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"[WarpBit] 找不到 warpbit_dit_meta.json: {ckpt_dir}\n"
                "请确认已将模型文件夹（含 transformer / transformer_2）放进 ComfyUI/models/diffusion_models/ 目录！"
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dtype = torch.bfloat16 if compute_dtype == "bfloat16" else torch.float16
        device = comfy.model_management.get_torch_device()

        if architecture in ("wan22_a14b", "wan21_14b", "auto"):
            from comfy.ldm.wan.model import WanModel

            cfg_file = ckpt_dir / "config.json"
            cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            dim = cfg.get("num_attention_heads", 40) * cfg.get("attention_head_dim", 128)
            diffusion_model = WanModel(
                model_type="t2v",
                patch_size=tuple(cfg.get("patch_size", [1, 2, 2])),
                text_len=512,
                in_dim=cfg.get("in_channels", 16),
                dim=dim,
                ffn_dim=cfg.get("ffn_dim", 13824),
                freq_dim=cfg.get("freq_dim", 256),
                text_dim=cfg.get("text_dim", 4096),
                out_dim=cfg.get("out_channels", 16),
                num_heads=cfg.get("num_attention_heads", 40),
                num_layers=cfg.get("num_layers", 40),
                qk_norm=True,
                cross_attn_norm=True,
                eps=cfg.get("eps", 1e-6),
                device="meta",
                dtype=dtype,
            )
            remap = _build_wan_comfy_remap(meta["weight_map"])
            info = patch_dit_module_from_safetensors(
                diffusion_model, ckpt_dir, device=device, raw_dtype=dtype, key_remap=remap
            )
            print(
                f"[ComfyUI-WarpBit] Loaded {ckpt_dir.name} ({info['mode'].upper()}) "
                f"-> {info['allocated_gib']} GiB VRAM (Zero CPU Block Offload!)"
            )
            model_cfg = comfy.model_detection.model_config_from_unet_config(
                {"model_type": "t2v", "dim": dim, "num_layers": cfg.get("num_layers", 40)}
            )
            model_base = model_cfg.get_model({}, "", device="cpu")
            model_base.diffusion_model = diffusion_model
            patcher = comfy.model_patcher.ModelPatcher(model_base, load_device=device, offload_device=torch.device("cpu"))
            return (patcher,)

        raise NotImplementedError(f"Unsupported architecture: {architecture}")


NODE_CLASS_MAPPINGS = {
    "WarpBitDiTLoader": WarpBitDiTLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WarpBitDiTLoader": "WarpBit DiT 模型加载器 (8G/12G显卡跑27B)",
}
