"""ComfyUI custom nodes for loading WarpBit-DiT (H4 4.125-bit & T2.5 / T2.5-1024S-X10) models.

Works 100% out-of-the-box on BOTH Windows ComfyUI (e.g., 秋叶整合包, zero compiler needed!)
and Linux/WSL2 ComfyUI (automatically using native CUDA .so kernels when compiled).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Allow standalone self-contained ComfyUI-WarpBit folder (no pip install needed!)
_THIS_DIR = Path(__file__).resolve().parent
if (_THIS_DIR / "warpbit").exists() and str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
elif (_THIS_DIR.parent / "warpbit").exists() and str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from warpbit.dit.linear import enable_dit_warm_cache
from warpbit.dit.loader import patch_dit_module_from_safetensors

_QUANT_SUFFIXES = (
    ".h4_qt",
    ".h4_s",
    ".t25_u4",
    ".t25_u1",
    ".t25_s",
    ".t1024_p",
    ".t1024_s0",
    ".t1024_sc",
    ".f2_p",
    ".f2_s0",
    ".f2_sc",
    ".f2_256_p",
    ".f2_256_s",
    ".bias",
)
_SPLIT_SUFFIXES = ("",) + _QUANT_SUFFIXES + (".weight",)


class SplitConcatWarpBitLinear(nn.Module):
    """Zero-overhead adapter uniting unfused Diffusers WarpBit linear layers (to_q/to_k/to_v/proj_mlp)
    into ComfyUI's fused QKV / linear1 interface (e.g. HunyuanVideo MMDiT) with ZERO extra VRAM."""

    def __init__(self, parts: list[nn.Module]) -> None:
        super().__init__()
        self.parts = nn.ModuleList(parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([p(x) for p in self.parts], dim=-1)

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
        for suf in _QUANT_SUFFIXES:
            if k.endswith(suf):
                remap[k[: -len(suf)]] = nk[: -len(suf)]
    return remap


def _detect_architecture(ckpt_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    cfg_file = ckpt_dir / "config.json"
    if cfg_file.exists():
        cls_name = json.loads(cfg_file.read_text(encoding="utf-8")).get("_class_name", "")
        if "HunyuanVideo" in cls_name:
            return "hunyuan_13b"
        if "LTX2" in cls_name or "LTXVideo" in cls_name:
            return "ltx2_19b"
        if "QwenImage" in cls_name:
            return "qwen_image_20b"
        if "Wan" in cls_name:
            return "wan22_a14b"
    meta_file = ckpt_dir / "warpbit_dit_meta.json"
    if meta_file.exists():
        keys = list(json.loads(meta_file.read_text(encoding="utf-8")).get("weight_map", {}).keys())[:40]
        if any("single_transformer_blocks." in k for k in keys):
            return "hunyuan_13b"
        if any("audio_attn" in k or "audio_ff" in k for k in keys):
            return "ltx2_19b"
        if any(".img_mod.1." in k or ".txt_mod.1." in k for k in keys):
            return "qwen_image_20b"
    return "wan22_a14b"


def _build_hunyuan_comfy_remap(weight_map: dict[str, str]) -> dict[str, str]:
    """Map Diffusers HunyuanVideoTransformer3DModel keys -> ComfyUI HunyuanVideo keys."""
    remap: dict[str, str] = {}
    for k in weight_map:
        nk = k
        nk = nk.replace("x_embedder.", "img_in.")
        nk = nk.replace("time_text_embed.timestep_embedder.linear_1.", "time_in.in_layer.")
        nk = nk.replace("time_text_embed.timestep_embedder.linear_2.", "time_in.out_layer.")
        nk = nk.replace("time_text_embed.guidance_embedder.linear_1.", "guidance_in.in_layer.")
        nk = nk.replace("time_text_embed.guidance_embedder.linear_2.", "guidance_in.out_layer.")
        nk = nk.replace("time_text_embed.text_embedder.linear_1.", "vector_in.in_layer.")
        nk = nk.replace("time_text_embed.text_embedder.linear_2.", "vector_in.out_layer.")
        if nk.startswith("context_embedder."):
            nk = nk.replace("context_embedder.", "txt_in.", 1)
            nk = nk.replace("proj_in.", "input_embedder.")
            nk = nk.replace("time_text_embed.timestep_embedder.linear_1.", "t_embedder.in_layer.")
            nk = nk.replace("time_text_embed.timestep_embedder.linear_2.", "t_embedder.out_layer.")
            nk = nk.replace("time_text_embed.text_embedder.linear_1.", "c_embedder.in_layer.")
            nk = nk.replace("time_text_embed.text_embedder.linear_2.", "c_embedder.out_layer.")
            nk = nk.replace("token_refiner.refiner_blocks.", "individual_token_refiner.blocks.")
            nk = nk.replace("norm_out.linear.", "adaLN_modulation.1.")
            nk = nk.replace("attn.to_out.0.", "self_attn.proj.")
            nk = nk.replace(".ff.net.0.proj.", ".mlp.0.")
            nk = nk.replace(".ff.net.2.", ".mlp.2.")
        elif nk.startswith("transformer_blocks."):
            nk = nk.replace("transformer_blocks.", "double_blocks.", 1)
            nk = nk.replace(".attn.to_out.0.", ".img_attn.proj.")
            nk = nk.replace(".attn.norm_q.weight", ".img_attn.norm.query_norm.scale")
            nk = nk.replace(".attn.norm_k.weight", ".img_attn.norm.key_norm.scale")
            nk = nk.replace(".attn.to_add_out.", ".txt_attn.proj.")
            nk = nk.replace(".attn.norm_added_q.weight", ".txt_attn.norm.query_norm.scale")
            nk = nk.replace(".attn.norm_added_k.weight", ".txt_attn.norm.key_norm.scale")
            nk = nk.replace(".ff.net.0.proj.", ".img_mlp.0.")
            nk = nk.replace(".ff.net.2.", ".img_mlp.2.")
            nk = nk.replace(".ff_context.net.0.proj.", ".txt_mlp.0.")
            nk = nk.replace(".ff_context.net.2.", ".txt_mlp.2.")
            nk = nk.replace(".norm1.linear.", ".img_mod.lin.")
            nk = nk.replace(".norm1_context.linear.", ".txt_mod.lin.")
        elif nk.startswith("single_transformer_blocks."):
            nk = nk.replace("single_transformer_blocks.", "single_blocks.", 1)
            nk = nk.replace(".proj_out.", ".linear2.")
            nk = nk.replace(".norm.linear.", ".modulation.lin.")
            nk = nk.replace(".attn.norm_q.weight", ".norm.query_norm.scale")
            nk = nk.replace(".attn.norm_k.weight", ".norm.key_norm.scale")
        elif nk.startswith("norm_out.linear."):
            nk = nk.replace("norm_out.linear.", "final_layer.adaLN_modulation.1.", 1)
        elif nk.startswith("proj_out."):
            nk = nk.replace("proj_out.", "final_layer.linear.", 1)
        elif nk.startswith("norm_out.norm."):
            nk = nk.replace("norm_out.norm.", "final_layer.norm_final.", 1)
        remap[k] = nk
        for suf in _QUANT_SUFFIXES:
            if k.endswith(suf):
                remap[k[: -len(suf)]] = nk[: -len(suf)]
    return remap


class WarpBitDiTLoader:
    """One-click WarpBit DiT Loader for ComfyUI (Wan2.2 27B MoE / LTX-2 19B / HunyuanVideo-13B on 8-12GB GPUs)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "warpbit_model": (_discover_warpbit_dirs(),),
                "architecture": (["auto", "wan22_a14b", "wan21_14b", "hunyuan_13b", "ltx2_19b", "qwen_image_20b"],),
                "compute_dtype": (["bfloat16", "float16"],),
            },
            "optional": {
                "custom_dir_override": ("STRING", {"default": "", "multiline": False}),
                "warm_cache_mb": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 256}),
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
        warm_cache_mb: int = 0,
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
        arch = _detect_architecture(ckpt_dir, architecture)

        if arch in ("wan22_a14b", "wan21_14b"):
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
            if warm_cache_mb > 0:
                enable_dit_warm_cache(diffusion_model, budget_mb=warm_cache_mb)
            print(
                f"[ComfyUI-WarpBit] Loaded {ckpt_dir.name} ({arch}, {info['mode'].upper()}) "
                f"-> {info['allocated_gib']} GiB VRAM (Zero CPU Block Offload!)"
            )
            model_cfg = comfy.model_detection.model_config_from_unet_config(
                {"model_type": "t2v", "dim": dim, "num_layers": cfg.get("num_layers", 40)}
            )
            model_base = model_cfg.get_model({}, "", device="cpu")
            model_base.diffusion_model = diffusion_model
            patcher = comfy.model_patcher.ModelPatcher(model_base, load_device=device, offload_device=torch.device("cpu"))
            return (patcher,)

        if arch == "hunyuan_13b":
            from comfy.ldm.hunyuan_video.model import HunyuanVideo

            cfg_file = ckpt_dir / "config.json"
            cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            hidden = cfg.get("num_attention_heads", 24) * cfg.get("attention_head_dim", 128)
            diffusion_model = HunyuanVideo(
                in_channels=cfg.get("in_channels", 16),
                out_channels=cfg.get("out_channels", 16),
                hidden_size=hidden,
                num_heads=cfg.get("num_attention_heads", 24),
                depth=cfg.get("num_layers", 20),
                depth_single_blocks=cfg.get("num_single_layers", 40),
                mlp_ratio=cfg.get("mlp_ratio", 4.0),
                guidance_embed=cfg.get("guidance_embeds", True),
                device="meta",
                dtype=dtype,
            )
            # Pre-attach SplitConcatWarpBitLinear slots for fused QKV & single_blocks.linear1
            remap = _build_hunyuan_comfy_remap(meta["weight_map"])
            for i, blk in enumerate(diffusion_model.double_blocks):
                blk.img_attn.qkv = SplitConcatWarpBitLinear([nn.Identity(), nn.Identity(), nn.Identity()])
                blk.txt_attn.qkv = SplitConcatWarpBitLinear([nn.Identity(), nn.Identity(), nn.Identity()])
                for j, nm in enumerate(("to_q", "to_k", "to_v")):
                    for suf in _SPLIT_SUFFIXES:
                        remap[f"transformer_blocks.{i}.attn.{nm}{suf}"] = f"double_blocks.{i}.img_attn.qkv.parts.{j}{suf}"
                for j, nm in enumerate(("add_q_proj", "add_k_proj", "add_v_proj")):
                    for suf in _SPLIT_SUFFIXES:
                        remap[f"transformer_blocks.{i}.attn.{nm}{suf}"] = f"double_blocks.{i}.txt_attn.qkv.parts.{j}{suf}"
            for i, blk in enumerate(diffusion_model.single_blocks):
                blk.linear1 = SplitConcatWarpBitLinear([nn.Identity(), nn.Identity(), nn.Identity(), nn.Identity()])
                for j, nm in enumerate(("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp")):
                    for suf in _SPLIT_SUFFIXES:
                        remap[f"single_transformer_blocks.{i}.{nm}{suf}"] = f"single_blocks.{i}.linear1.parts.{j}{suf}"
            for i, blk in enumerate(diffusion_model.txt_in.individual_token_refiner.blocks):
                blk.self_attn.qkv = SplitConcatWarpBitLinear([nn.Identity(), nn.Identity(), nn.Identity()])
                for j, nm in enumerate(("to_q", "to_k", "to_v")):
                    for suf in _SPLIT_SUFFIXES:
                        remap[f"context_embedder.token_refiner.refiner_blocks.{i}.attn.{nm}{suf}"] = (
                            f"txt_in.individual_token_refiner.blocks.{i}.self_attn.qkv.parts.{j}{suf}"
                        )

            info = patch_dit_module_from_safetensors(
                diffusion_model, ckpt_dir, device=device, raw_dtype=dtype, key_remap=remap
            )
            if warm_cache_mb > 0:
                enable_dit_warm_cache(diffusion_model, budget_mb=warm_cache_mb)
            # Undo Diffusers scale/shift swap on final_layer.adaLN_modulation.1 back to ComfyUI (shift, scale)
            mod_lin = diffusion_model.final_layer.adaLN_modulation[1]
            for attr in ("weight", "bias"):
                p = getattr(mod_lin, attr, None)
                if p is not None:
                    sc, sh = p.data.chunk(2, dim=0)
                    p.data.copy_(torch.cat([sh, sc], dim=0))

            print(
                f"[ComfyUI-WarpBit] Loaded {ckpt_dir.name} (HunyuanVideo-13B, {info['mode'].upper()}) "
                f"-> {info['allocated_gib']} GiB VRAM (Zero CPU Block Offload!)"
            )
            model_cfg = comfy.model_detection.model_config_from_unet_config(
                {"image_model": "hunyuan_video", "hidden_size": hidden, "depth": cfg.get("num_layers", 20)}
            )
            model_base = model_cfg.get_model({}, "", device="cpu")
            model_base.diffusion_model = diffusion_model
            patcher = comfy.model_patcher.ModelPatcher(model_base, load_device=device, offload_device=torch.device("cpu"))
            return (patcher,)

        if arch == "ltx2_19b":
            from diffusers import LTX2VideoTransformer3DModel
            from warpbit.dit.loader import load_warpbit_dit_into_module

            transformer, info = load_warpbit_dit_into_module(
                LTX2VideoTransformer3DModel, ckpt_dir, device=device, raw_dtype=dtype
            )
            if warm_cache_mb > 0:
                enable_dit_warm_cache(transformer, budget_mb=warm_cache_mb)
            print(
                f"[ComfyUI-WarpBit] Loaded {ckpt_dir.name} (LTX-2 19B Audio+Video, {info['mode'].upper()}) "
                f"-> {info['allocated_gib']} GiB VRAM (Zero CPU Block Offload!)"
            )
            return (transformer,)

        if arch == "qwen_image_20b":
            from comfy.ldm.qwen_image.model import QwenImageTransformer2DModel as ComfyQwenImage

            cfg_file = ckpt_dir / "config.json"
            cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            diffusion_model = ComfyQwenImage(
                patch_size=cfg.get("patch_size", 2),
                in_channels=cfg.get("in_channels", 64),
                out_channels=cfg.get("out_channels", 16),
                num_layers=cfg.get("num_layers", 60),
                attention_head_dim=cfg.get("attention_head_dim", 128),
                num_attention_heads=cfg.get("num_attention_heads", 24),
                joint_attention_dim=cfg.get("joint_attention_dim", 3584),
                axes_dims_rope=tuple(cfg.get("axes_dims_rope", [16, 56, 56])),
                device="meta",
                dtype=dtype,
            )
            info = patch_dit_module_from_safetensors(
                diffusion_model, ckpt_dir, device=device, raw_dtype=dtype
            )
            if warm_cache_mb > 0:
                enable_dit_warm_cache(diffusion_model, budget_mb=warm_cache_mb)
            print(
                f"[ComfyUI-WarpBit] Loaded {ckpt_dir.name} (Qwen-Image 20B, {info['mode'].upper()}) "
                f"-> {info['allocated_gib']} GiB VRAM (Zero CPU Block Offload!)"
            )
            model_cfg = comfy.model_detection.model_config_from_unet_config(
                {"image_model": "qwen_image", "num_layers": cfg.get("num_layers", 60)}
            )
            model_base = model_cfg.get_model({}, "", device="cpu")
            model_base.diffusion_model = diffusion_model
            patcher = comfy.model_patcher.ModelPatcher(model_base, load_device=device, offload_device=torch.device("cpu"))
            return (patcher,)

        raise NotImplementedError(f"Unsupported architecture: {arch}")


NODE_CLASS_MAPPINGS = {
    "WarpBitDiTLoader": WarpBitDiTLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WarpBitDiTLoader": "WarpBit DiT 模型加载器 (8G/12G显卡跑Wan2.2/LTX2/混元13B/千问生图20B)",
}
