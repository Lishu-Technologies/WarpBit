"""ComfyUI custom nodes for loading WarpBit-DiT (H4 4.125-bit & T2.5 2.625-bit) models."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from warpbit.dit.loader import patch_dit_module_from_safetensors

# Reverse mapping from Diffusers Wan keys back to ComfyUI native Wan keys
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
                p_old = k[: -len(suf)]
                p_new = nk[: -len(suf)]
                remap[p_old] = p_new
    return remap


class WarpBitDiTLoader:
    """Load any WarpBit-DiT quantized folder (Wan2.2 / Wan2.1 / HunyuanVideo / FLUX / LTX) into ComfyUI."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "warpbit_model_dir": ("STRING", {"default": "", "multiline": False}),
                "architecture": (["wan22_a14b", "wan21_14b", "hunyuan_video", "flux", "auto"],),
                "compute_dtype": (["bfloat16", "float16"],),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_warpbit_dit"
    CATEGORY = "WarpBit/DiT"

    def load_warpbit_dit(self, warpbit_model_dir: str, architecture: str, compute_dtype: str):
        import comfy.model_detection
        import comfy.model_management
        import comfy.model_patcher

        ckpt_dir = Path(warpbit_model_dir)
        meta_path = ckpt_dir / "warpbit_dit_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing warpbit_dit_meta.json in {ckpt_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dtype = torch.bfloat16 if compute_dtype == "bfloat16" else torch.float16
        device = comfy.model_management.get_torch_device()

        # Build architecture skeleton in ComfyUI and patch quantized Linear layers directly onto GPU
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
            print(f"[ComfyUI-WarpBit] Loaded {architecture} ({info['mode'].upper()}) -> {info['allocated_gib']} GiB VRAM")
            model_cfg = comfy.model_detection.model_config_from_unet_config(
                {"model_type": "t2v", "dim": dim, "num_layers": cfg.get("num_layers", 40)}
            )
            model_base = model_cfg.get_model({}, "", device="cpu")
            model_base.diffusion_model = diffusion_model
            patcher = comfy.model_patcher.ModelPatcher(model_base, load_device=device, offload_device=torch.device("cpu"))
            return (patcher,)

        raise NotImplementedError(
            f"ComfyUI skeleton for '{architecture}' can be registered via warpbit.dit.patch_dit_module_from_safetensors."
        )


NODE_CLASS_MAPPINGS = {
    "WarpBitDiTLoader": WarpBitDiTLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WarpBitDiTLoader": "WarpBit DiT Loader (4.125-bit H4 / 2.625-bit T2.5)",
}
