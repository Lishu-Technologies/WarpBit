# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ComfyUI diffusion key remappers (Wan2.2, Z-Image, ACE-Step 1.5) and multimodal CLI helpers."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

import torch
import torch.nn as nn

from comfyui_warpbit.nodes import (
    NODE_CLASS_MAPPINGS,
    _build_comfy_meta_sd,
    _create_fused_qkv_module,
    _is_acestep15_diffusers_gguf,
    _is_wan_diffusers_gguf,
    _is_zimage_diffusers_gguf,
    _map_acestep15_diffusers_key_to_comfy,
    _map_wan_diffusers_key_to_comfy,
    _map_zimage_diffusers_key_to_comfy,
)
from warpbit_runtime.chat_cli import _extract_openai_messages
from warpbit_runtime.gguf_loader import GGUFTensorEntry, ParsedGGUF


def _fake_parsed(arch: str, tensor_shapes: dict[str, tuple[int, ...]]) -> ParsedGGUF:
    tensors = {
        k: GGUFTensorEntry(name=k, tid=30, shape=shp, rel_off=0, nbytes=0)
        for k, shp in tensor_shapes.items()
    }
    return ParsedGGUF(
        path=Path("synthetic.gguf"),
        version=3,
        kv={"general.architecture": arch},
        tensors=tensors,
        data_offset=64,
    )


def test_comfyui_node_exports() -> None:
    assert "WarpBitLoaderGGUF" in NODE_CLASS_MAPPINGS
    assert "WarpBitACEStepPatcher" in NODE_CLASS_MAPPINGS
    assert "WarpBitRuntimeLoRALoader" in NODE_CLASS_MAPPINGS


def test_zimage_diffusers_detection_and_meta_sd() -> None:
    parsed = _fake_parsed(
        "lumina2",
        {
            "warpbit.cb_h4_f16": (16,),
            "all_final_layer.2-1.linear.weight": (64, 3840),
            "all_final_layer.2-1.adaLN_modulation.1.weight": (3840, 256),
            "all_x_embedder.2-1.weight": (3840, 64),
            "cap_embedder.1.weight": (3840, 2560),
            "cap_pad_token": (1, 3840),
            "noise_refiner.0.attention.norm_q.weight": (128,),
            "noise_refiner.0.attention.norm_k.weight": (128,),
            "noise_refiner.0.attention.to_q.weight": (3840, 3840),
            "noise_refiner.0.attention.to_k.weight": (3840, 3840),
            "noise_refiner.0.attention.to_v.weight": (3840, 3840),
            "noise_refiner.0.attention.to_out.0.weight": (3840, 3840),
            "layers.0.attention.to_q.weight": (3840, 3840),
            "layers.0.attention.to_k.weight": (3840, 3840),
            "layers.0.attention.to_v.weight": (3840, 3840),
            "layers.0.attention.to_out.0.weight": (3840, 3840),
        },
    )
    assert _is_zimage_diffusers_gguf(parsed)
    meta_sd, mode = _build_comfy_meta_sd(parsed)
    assert mode == "zimage"
    # ComfyUI lumina2/z-image detection contract (comfy/model_detection.py L598-L635)
    assert "diffusion_model.cap_embedder.1.weight" in meta_sd
    assert "diffusion_model.noise_refiner.0.attention.k_norm.weight" in meta_sd
    assert "diffusion_model.noise_refiner.0.attention.q_norm.weight" in meta_sd
    assert "diffusion_model.noise_refiner.0.attention.qkv.weight" in meta_sd
    assert tuple(meta_sd["diffusion_model.noise_refiner.0.attention.qkv.weight"].shape) == (11520, 3840)
    assert tuple(meta_sd["diffusion_model.layers.0.attention.qkv.weight"].shape) == (11520, 3840)
    assert "diffusion_model.layers.0.attention.out.weight" in meta_sd
    assert "diffusion_model.final_layer.linear.weight" in meta_sd
    assert "diffusion_model.x_embedder.weight" in meta_sd
    assert "diffusion_model.cap_pad_token" in meta_sd
    assert _map_zimage_diffusers_key_to_comfy("all_x_embedder.2-1.bias") == "x_embedder.bias"


def test_fused_qkv_module_concatenation() -> None:
    q = nn.Linear(8, 8, bias=False)
    k = nn.Linear(8, 8, bias=False)
    v = nn.Linear(8, 8, bias=False)
    fused = _create_fused_qkv_module(q, k, v)
    x = torch.randn(2, 5, 8)
    y = fused(x)
    ref = torch.cat((q(x), k(x), v(x)), dim=-1)
    assert torch.allclose(y, ref, atol=1e-6)


def test_acestep15_diffusers_key_mapping() -> None:
    parsed = _fake_parsed(
        "acestep_v15_xl",
        {
            "proj_in_conv.weight": (2560, 192, 2),
            "proj_out_conv.weight": (2560, 64, 2),
            "time_embed_r.linear_1.weight": (2560, 256),
            "layers.0.self_attn.to_q.weight": (4096, 2560),
            "layers.0.self_attn.to_out.0.weight": (2560, 4096),
            "layers.0.self_attn.norm_q.weight": (128,),
            "layers.0.cross_attn.to_k.weight": (1024, 2560),
            "layers.0.cross_attn.norm_k.weight": (128,),
            "layers.0.mlp.gate_proj.weight": (9728, 2560),
        },
    )
    assert _is_acestep15_diffusers_gguf(parsed)
    assert _map_acestep15_diffusers_key_to_comfy("proj_in_conv.weight") == "proj_in.1.weight"
    assert _map_acestep15_diffusers_key_to_comfy("proj_out_conv.bias") == "proj_out.1.bias"
    assert _map_acestep15_diffusers_key_to_comfy("layers.0.self_attn.to_q.weight") == "layers.0.self_attn.q_proj.weight"
    assert _map_acestep15_diffusers_key_to_comfy("layers.0.self_attn.to_out.0.weight") == "layers.0.self_attn.o_proj.weight"
    assert _map_acestep15_diffusers_key_to_comfy("layers.0.cross_attn.norm_k.weight") == "layers.0.cross_attn.k_norm.weight"
    assert _map_acestep15_diffusers_key_to_comfy("layers.0.mlp.gate_proj.weight") == "layers.0.mlp.gate_proj.weight"


def test_wan22_diffusers_key_mapping() -> None:
    parsed = _fake_parsed(
        "wan22_i2v",
        {
            "condition_embedder.time_embedder.linear_1.weight": (5120, 256),
            "blocks.0.attn1.to_q.weight": (5120, 5120),
            "scale_shift_table": (1, 2, 5120),
        },
    )
    assert _is_wan_diffusers_gguf(parsed)
    assert _map_wan_diffusers_key_to_comfy("condition_embedder.time_embedder.linear_1.weight") == "time_embedding.0.weight"
    assert _map_wan_diffusers_key_to_comfy("blocks.0.attn1.to_out.0.weight") == "blocks.0.self_attn.o.weight"
    assert _map_wan_diffusers_key_to_comfy("scale_shift_table") == "head.modulation"


def test_openai_multimodal_message_extraction() -> None:
    raw = [
        {"role": "system", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "What is shown?"},
            ],
        },
    ]
    msgs, imgs = _extract_openai_messages(raw)
    assert len(imgs) == 1
    assert imgs[0].startswith("data:image/png;base64,")
    assert msgs[1]["content"][0] == {"type": "image"}
    assert msgs[1]["content"][1] == {"type": "text", "text": "What is shown?"}
