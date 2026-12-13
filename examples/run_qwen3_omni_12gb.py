"""Drop-in Zero-Offload Inference Engine for Qwen3-Omni-30B-A3B-WarpBit-T1.5 on Single 12 GB GPU!

Auto-detects and loads BOTH:
  - WarpBit v0.6 (`warpbit_v6_moe_meta.json`): 100% Data-Free F2-Chirp + 384B-Keyed 1.50-bit 128E MoE
    (48L Thinker + 20L Talker via 1-launch SMEM 3D MoE CUDA kernel) + H4-Chirp Dense + Lossless BF16 Vocoder/Norms (~8.4 GiB VRAM!).
  - Legacy WarpBit v0.2 (`warpbit_omni_index.json`): 0-LUT 1024-state T1.5/T2.0 + H4-G128 (~9.2 GiB VRAM).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import wave
from pathlib import Path

os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.cpp_extension import load
from transformers import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeProcessor,
)

CUDA_SRC = str(REPO_ROOT / "csrc" / "qwen3_omni_kernels.cu")


# =============================================================================
# Shared Helpers
# =============================================================================

def map_ckpt_key_to_model(k: str) -> str:
    """Map Qwen3-Omni-30B-A3B checkpoint key names to transformers Qwen3OmniMoeForConditionalGeneration paths."""
    if k.startswith("thinker.audio_tower.") or k == "thinker.audio_tower":
        return "thinker.model." + k[len("thinker."):]
    if k.startswith("thinker.visual.") or k == "thinker.visual":
        return "thinker.model." + k[len("thinker."):]
    if (
        k.startswith("thinker.model.layers.")
        or k.startswith("thinker.model.embed_tokens.")
        or k == "thinker.model.embed_tokens"
        or k.startswith("thinker.model.norm.")
        or k == "thinker.model.norm"
    ):
        return "thinker.model.language_model." + k[len("thinker.model."):]
    return k


def set_module_by_path(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = new_mod
    else:
        setattr(cur, last, new_mod)


def get_module_by_path(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def _reinit_nonpersistent_buffers(model, cfg, device: str):
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeRotaryEmbedding,
        Qwen3OmniMoeTalkerRotaryEmbedding,
        Qwen3OmniMoeThinkerTextRotaryEmbedding,
        Qwen3OmniMoeVisionRotaryEmbedding,
        SinusoidsPositionEmbedding,
    )
    ap = model.thinker.model.audio_tower.positional_embedding
    model.thinker.model.audio_tower.positional_embedding = SinusoidsPositionEmbedding(
        ap.positional_embedding.shape[0], ap.positional_embedding.shape[1]
    ).to(device)
    model.thinker.model.visual.rotary_pos_emb = Qwen3OmniMoeVisionRotaryEmbedding(
        cfg.thinker_config.vision_config
    ).to(device)
    model.thinker.model.language_model.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(
        cfg.thinker_config.text_config
    ).to(device)
    model.talker.model.rotary_emb = Qwen3OmniMoeTalkerRotaryEmbedding(
        cfg.talker_config.text_config
    ).to(device)
    model.talker.code_predictor.model.rotary_emb = Qwen3OmniMoeRotaryEmbedding(
        cfg.talker_config.code_predictor_config
    ).to(device)
    model.code2wav.pre_transformer.rotary_emb = Qwen3OmniMoeRotaryEmbedding(
        cfg.code2wav_config
    ).to(device)
    c2w_cfg = cfg.code2wav_config
    model.code2wav.register_buffer(
        "code_offset",
        torch.arange(c2w_cfg.num_quantizers, device=device, dtype=torch.int64).view(1, -1, 1) * c2w_cfg.codebook_size,
        persistent=False,
    )


def _check_zero_meta(model, device: str):
    for name, mod in model.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                print(f"  [WARN] Unfilled meta buffer: {name}.{bname}", flush=True)
                mod._buffers[bname] = torch.zeros_like(buf, device=device)
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.is_meta:
                print(f"  [WARN] Unfilled meta param: {name}.{pname} {tuple(p.shape)}", flush=True)
                mod._parameters[pname] = nn.Parameter(torch.zeros_like(p, device=device), requires_grad=False)


# =============================================================================
# WarpBit v0.6 Native Loader (F2-Chirp + 384B Vault 1.50b 128E MoE + H4-Chirp)
# =============================================================================

class _V6H4Scratch:
    def __init__(self, device: torch.device):
        self.tmp = torch.empty((8, 8 * 262144), device=device, dtype=torch.float32)
        self.prefill = torch.empty((32 * 1024 * 1024,), device=device, dtype=torch.float16)


class WarpBitV6H4Linear(nn.Module):
    """4.125-bit F2-Chirp H4 Tensor Core Linear with optional bias."""

    def __init__(self, qt: torch.Tensor, s: torch.Tensor, rows: int, k: int, scratch: _V6H4Scratch, bias: torch.Tensor | None = None):
        super().__init__()
        from warpbit.kernels import get_h4_lib
        self.register_buffer("h4_qt", qt, persistent=False)
        self.register_buffer("h4_s", s, persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        self.rows = rows
        self.k = k
        self.scratch = scratch
        self.lib = get_h4_lib()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        st = torch.cuda.current_stream(x.device).cuda_stream
        x_h = torch.empty_like(x2d)
        self.lib.launch_h4_f2chirp128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, st)
        need = self.rows * self.k
        if m <= 32 or need > self.scratch.prefill.numel():
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            split = 1 if self.rows >= 8192 else (2 if self.k >= 4096 else 1)
            warps = 8 if self.rows >= 4096 else 4
            rt = 2 if self.rows >= 2048 else 1
            for m0 in range(0, m, 8):
                m1 = min(m, m0 + 8)
                self.lib.launch_h4_project_fp16(
                    self.h4_qt.data_ptr(), self.h4_s.data_ptr(),
                    x_h[m0:m1].data_ptr(), y[m0:m1].data_ptr(), self.scratch.tmp.data_ptr(),
                    self.rows, self.k, m1 - m0, split, warps, rt, st,
                )
        else:
            w_f16 = self.scratch.prefill[:need].view(self.rows, self.k)
            self.lib.launch_h4_decode_from_tiled_fp16(
                self.h4_qt.data_ptr(), self.h4_s.data_ptr(), w_f16.data_ptr(), self.rows, self.k, st
            )
            y = F.linear(x_h, w_f16)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


class WarpBitV6H4Embed(nn.Module):
    """4.125-bit G128 Embedding on GPU via launch_h4_embed_fp16."""

    def __init__(self, qr: torch.Tensor, s: torch.Tensor, vocab: int, k: int, out_dtype: torch.dtype):
        super().__init__()
        from warpbit.kernels import get_h4_lib
        self.register_buffer("h4_qr", qr, persistent=False)
        self.register_buffer("h4_s", s, persistent=False)
        self.vocab = vocab
        self.k = k
        self.out_dtype = out_dtype
        self.lib = get_h4_lib()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.reshape(-1).to(torch.int64).contiguous()
        n = int(ids.numel())
        out = torch.empty((n, self.k), device=input_ids.device, dtype=torch.float16)
        if n > 0:
            st = torch.cuda.current_stream(input_ids.device).cuda_stream
            self.lib.launch_h4_embed_fp16(
                self.h4_qr.data_ptr(), self.h4_s.data_ptr(), ids.data_ptr(), out.data_ptr(),
                n, self.k, self.vocab, st,
            )
        return out.view(*input_ids.shape, self.k).to(self.out_dtype)


class WarpBitV6OmniExperts(nn.Module):
    """1.50b (bits=3) / 2.00b (bits=4) 1-Launch 100%-Active-Warp SMEM 3D MoE Experts for Thinker & Talker (128E Top-8)."""

    def __init__(self, gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge_u32, bits: int = 3):
        super().__init__()
        from warpbit.kernels import get_h4_lib
        from warpbit.v6._ext import get_f2v3_ext
        self.register_buffer("gu_p", gu_p, persistent=False)
        self.register_buffer("gu_s0", gu_s0, persistent=False)
        self.register_buffer("gu_sc", gu_sc, persistent=False)
        self.register_buffer("dn_p", dn_p, persistent=False)
        self.register_buffer("dn_s0", dn_s0, persistent=False)
        self.register_buffer("dn_sc", dn_sc, persistent=False)
        self.edge_u32 = edge_u32
        self.bits = int(bits)
        self.ext = get_f2v3_ext()
        self.lh = get_h4_lib()

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        T, H = hidden_states.shape
        K_top = top_k_index.shape[1]
        x16 = hidden_states.to(torch.float16).contiguous()
        st = torch.cuda.current_stream(hidden_states.device).cuda_stream
        x_rot = torch.empty_like(x16)
        self.lh.launch_h4_f2chirp128_fp16(x16.data_ptr(), x_rot.data_ptr(), T, H, st)

        ids_flat = top_k_index.reshape(-1).to(torch.int64).contiguous()
        gu_out = self.ext.f2_moe_gemv_v4_fp16(self.gu_p, self.gu_s0, self.gu_sc, x_rot, ids_flat, self.edge_u32, self.bits)
        gate, up = gu_out.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()
        mid_rot = torch.empty_like(mid)
        self.lh.launch_h4_f2chirp128_fp16(mid.data_ptr(), mid_rot.data_ptr(), T * K_top, mid.size(-1), st)
        dn_out = self.ext.f2_moe_gemv_v4_fp16(self.dn_p, self.dn_s0, self.dn_sc, mid_rot, ids_flat, self.edge_u32, self.bits)
        dn_out = dn_out.view(T, K_top, H)
        out = (dn_out * top_k_weights.to(torch.float16).unsqueeze(-1)).sum(dim=1)
        return out.to(orig_dtype)


def _load_v6_qwen3_omni(ckpt: Path, device: str = "cuda"):
    from warpbit.kernels import get_h4_lib
    from warpbit.v6 import VaultKey
    from warpbit.v6._ext import get_f2v3_ext

    t0 = time.perf_counter()
    dev = torch.device(device)
    dtype = torch.bfloat16

    ext = get_f2v3_ext()
    lh = get_h4_lib()
    vk_raw = json.loads((ckpt / "vault_key_384b.json").read_text(encoding="utf-8"))
    vault = VaultKey(
        name=vk_raw["name"],
        p_ord=torch.tensor(vk_raw["p_ord"], dtype=torch.uint8),
        p_pos=torch.tensor(vk_raw["p_pos"], dtype=torch.uint8),
        c_phi=torch.tensor(vk_raw["c_phi"], dtype=torch.int64),
        digest=torch.tensor(vk_raw["digest"], dtype=torch.uint8),
    )
    vault.upload_to_gpu(dev)
    edge_caches = {b: ext.build_f2_edge_cache(b).to(dev) for b in (2, 3, 4)}
    scratch = _V6H4Scratch(dev)

    cfg = Qwen3OmniMoeConfig.from_json_file(str(ckpt / "config.json"))
    with torch.device("meta"):
        model = Qwen3OmniMoeForConditionalGeneration(cfg)

    meta = json.loads((ckpt / "warpbit_v6_moe_meta.json").read_text(encoding="utf-8"))
    gwm: dict[str, str] = meta["gpu_weight_map"]
    shards = {sh: safe_open(str(ckpt / sh), framework="pt", device="cpu") for sh in set(gwm.values())}

    def get_t(key: str) -> torch.Tensor:
        return shards[gwm[key]].get_tensor(key)

    # Collect raw biases first so we can attach them to WarpBitV6H4Linear
    raw_tensors: dict[str, torch.Tensor] = {}
    for k in gwm:
        if k.startswith("raw::"):
            mk = map_ckpt_key_to_model(k[5:])
            t = get_t(k)
            if t.dtype.is_floating_point and t.dtype != torch.float32:
                t = t.to(dtype)
            raw_tensors[mk] = t.to(dev, non_blocking=True)

    # 1. H4-G128 Embeddings (.h4_qr)
    n_h4_emb = 0
    for k in gwm:
        if k.endswith(".h4_qr"):
            base_k = k[:-6]
            mp = map_ckpt_key_to_model(base_k)
            qr = get_t(k).to(dev, non_blocking=True)
            sc = get_t(f"{base_k}.h4_s").to(dev, non_blocking=True)
            set_module_by_path(model, mp, WarpBitV6H4Embed(qr, sc, int(qr.size(0)), int(qr.size(1) * 2), dtype))
            n_h4_emb += 1

    # 2. H4-Chirp Linears (.h4_qt) — or dequantize tiny H4-Chirp Embeddings (e.g. codec_embedding) once on GPU
    n_h4_lin = 0
    for k in gwm:
        if k.endswith(".h4_qt"):
            base_k = k[:-6]
            mp = map_ckpt_key_to_model(base_k)
            qt = get_t(k).to(dev, non_blocking=True)
            sc = get_t(f"{base_k}.h4_s").to(dev, non_blocking=True)
            rows, cols = int(sc.size(0)), int(sc.size(1) * 128)
            orig = get_module_by_path(model, mp)
            if isinstance(orig, nn.Embedding):
                # Decode tiled H4-Chirp back to BF16 weight matrix (tiny ~6 MiB)
                w_rot = torch.empty((rows, cols), device=dev, dtype=torch.float16)
                st = torch.cuda.current_stream(dev).cuda_stream
                lh.launch_h4_decode_from_tiled_fp16(qt.data_ptr(), sc.data_ptr(), w_rot.data_ptr(), rows, cols, st)
                w_unrot = torch.empty_like(w_rot)
                lh.launch_h4_f2chirp128_fp16(w_rot.data_ptr(), w_unrot.data_ptr(), rows, cols, st)
                orig._parameters["weight"] = nn.Parameter(w_unrot.to(dtype).contiguous(), requires_grad=False)
                del qt, sc, w_rot, w_unrot
            else:
                bias = raw_tensors.pop(f"{mp}.bias", None)
                set_module_by_path(model, mp, WarpBitV6H4Linear(qt, sc, rows, cols, scratch, bias=bias))
                n_h4_lin += 1

    # 3. 68 MoE Expert blocks (48 Thinker + 20 Talker) stacked into 1-Launch 3D MoE CUDA kernels!
    moe_groups: list[tuple[str, str, int]] = [
        ("thinker.model.layers", "thinker.model.language_model.layers", cfg.thinker_config.text_config.num_hidden_layers),
        ("talker.model.layers", "talker.model.layers", cfg.talker_config.text_config.num_hidden_layers),
    ]
    n_moe = 0
    for src_pref, dst_pref, n_l in moe_groups:
        n_exp = cfg.thinker_config.text_config.num_experts if "thinker" in src_pref else cfg.talker_config.text_config.num_experts
        for li in range(n_l):
            sp = f"{src_pref}.{li}.mlp.experts"
            if f"{sp}.0.gate_proj.f2_p" not in gwm:
                continue
            gu_p = torch.stack([
                torch.cat([get_t(f"{sp}.{e}.gate_proj.f2_p"), get_t(f"{sp}.{e}.up_proj.f2_p")], dim=0)
                for e in range(n_exp)
            ], dim=0).to(dev, non_blocking=True)
            gu_s0 = torch.stack([
                torch.cat([get_t(f"{sp}.{e}.gate_proj.f2_s0"), get_t(f"{sp}.{e}.up_proj.f2_s0")], dim=0)
                for e in range(n_exp)
            ], dim=0).to(dev, non_blocking=True)
            gu_sc = torch.stack([
                torch.cat([get_t(f"{sp}.{e}.gate_proj.f2_sc"), get_t(f"{sp}.{e}.up_proj.f2_sc")], dim=0)
                for e in range(n_exp)
            ], dim=0).to(dev, non_blocking=True)
            dn_p = torch.stack([get_t(f"{sp}.{e}.down_proj.f2_p") for e in range(n_exp)], dim=0).to(dev, non_blocking=True)
            dn_s0 = torch.stack([get_t(f"{sp}.{e}.down_proj.f2_s0") for e in range(n_exp)], dim=0).to(dev, non_blocking=True)
            dn_sc = torch.stack([get_t(f"{sp}.{e}.down_proj.f2_sc") for e in range(n_exp)], dim=0).to(dev, non_blocking=True)
            bits_l = int(gu_p.size(-1) // 2)
            set_module_by_path(model, f"{dst_pref}.{li}.mlp.experts", WarpBitV6OmniExperts(gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge_caches[bits_l], bits=bits_l))
            n_moe += 1

    # 4. Assign remaining lossless BF16/FP32 parameters & buffers
    assigned = 0
    for pname, tensor in raw_tensors.items():
        parts = pname.split(".")
        parent = get_module_by_path(model, ".".join(parts[:-1]))
        attr = parts[-1]
        if attr in parent._parameters:
            parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
        elif attr in parent._buffers:
            parent._buffers[attr] = tensor
        else:
            parent.register_buffer(attr, tensor, persistent=False)
        assigned += 1

    _reinit_nonpersistent_buffers(model, cfg, device)
    _check_zero_meta(model, device)

    shards.clear()
    gc.collect()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(dev) / 1024**3
    print(
        f"[WarpBit v0.6 Qwen3-Omni-30B-A3B-T1.5 LOADED] {time.perf_counter()-t0:.2f}s | "
        f"H4Lin={n_h4_lin} | H4Emb={n_h4_emb} | MoE3D={n_moe} | Raw={assigned} | VRAM={vram_gb:.3f} GiB",
        flush=True,
    )
    return model.eval()


# =============================================================================
# Legacy WarpBit v0.2 Loader (warpbit_omni_index.json)
# =============================================================================

def get_omni_ext():
    return load(
        name="warpbit_qwen3_omni_cuda_v1",
        sources=[CUDA_SRC],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


class WarpBitH4Linear(nn.Module):
    def __init__(self, ext, packed_q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.ext = ext
        self.register_buffer("h4_p", packed_q, persistent=False)
        self.register_buffer("h4_s", scales, persistent=False)
        self.register_buffer("bias", bias, persistent=False) if bias is not None else setattr(self, "bias", None)
        self.out_features = int(packed_q.size(0))
        self.in_features = int(scales.size(1)) * 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape, orig_dtype = x.shape, x.dtype
        x2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        x_had = self.ext.fwht128_bf16(x2d)
        if int(x_had.size(0)) <= 6:
            y = self.ext.gemv_h4_g128_bf16(x_had, self.h4_p, self.h4_s)
        else:
            y = F.linear(x_had, self.ext.dequant_h4_g128_bf16(self.h4_p, self.h4_s))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        y = y.view(*orig_shape[:-1], self.out_features)
        return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)


class WarpBitH4Embedding(nn.Module):
    def __init__(self, ext, packed_q: torch.Tensor, scales: torch.Tensor):
        super().__init__()
        self.ext = ext
        self.register_buffer("h4_p", packed_q, persistent=False)
        self.register_buffer("h4_s", scales, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.ext.fwht128_bf16(self.ext.embed_h4_g128_bf16(input_ids, self.h4_p, self.h4_s))


class WarpBit1024sExperts(nn.Module):
    def __init__(self, ext, gu_p, gu_s0, gu_s, dn_p, dn_s0, dn_s, bits: int):
        super().__init__()
        self.ext, self.bits = ext, bits
        for n, t in [("gu_p", gu_p), ("gu_s0", gu_s0), ("gu_s", gu_s), ("dn_p", dn_p), ("dn_s0", dn_s0), ("dn_s", dn_s)]:
            self.register_buffer(n, t, persistent=False)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        orig_dtype = hidden_states.dtype
        out = self.ext.moe_forward_1024s_0lut(
            hidden_states.to(torch.bfloat16).contiguous(),
            top_k_index.to(torch.int64).contiguous(),
            top_k_weights.to(torch.bfloat16).contiguous(),
            self.gu_p, self.gu_s0, self.gu_s, self.dn_p, self.dn_s0, self.dn_s, self.bits,
        )
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def _load_v02_qwen3_omni(ckpt: Path, device: str = "cuda"):
    t0 = time.perf_counter()
    ext = get_omni_ext()
    cfg = Qwen3OmniMoeConfig.from_json_file(str(ckpt / "config.json"))
    with torch.device("meta"):
        model = Qwen3OmniMoeForConditionalGeneration(cfg)
    wmap = json.load(open(ckpt / "warpbit_omni_index.json"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)
    h4_pairs, h4_biases, moe_packs, bf16_params = {}, {}, {}, {}
    for sh, keys in sorted(by_shard.items()):
        with safe_open(str(ckpt / sh), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                mk = map_ckpt_key_to_model(k)
                if mk.endswith(".weight.h4_p"):
                    h4_pairs.setdefault(mk[:-len(".weight.h4_p")], {})["p"] = t.to(device, non_blocking=True)
                elif mk.endswith(".weight.h4_s"):
                    h4_pairs.setdefault(mk[:-len(".weight.h4_s")], {})["s"] = t.to(device, non_blocking=True)
                elif ".mlp.experts." in mk and mk.endswith(("_p", "_s0", "_s")):
                    idx_e = mk.index(".mlp.experts.") + len(".mlp.experts")
                    moe_packs.setdefault(mk[:idx_e], {})[mk[idx_e + 1:]] = t.to(device, non_blocking=True)
                else:
                    bf16_params[mk] = t.to(device, non_blocking=True)
    for mp in list(h4_pairs.keys()):
        if mp + ".bias" in bf16_params:
            h4_biases[mp] = bf16_params.pop(mp + ".bias")
    for mp, d in h4_pairs.items():
        orig = get_module_by_path(model, mp)
        set_module_by_path(model, mp, WarpBitH4Embedding(ext, d["p"], d["s"]) if isinstance(orig, nn.Embedding) else WarpBitH4Linear(ext, d["p"], d["s"], h4_biases.get(mp)))
    for epath, d in moe_packs.items():
        pfx, bits = ("t15", 3) if "gate_up_proj.t15_p" in d else ("t20", 4)
        set_module_by_path(model, epath, WarpBit1024sExperts(ext, d[f"gate_up_proj.{pfx}_p"], d[f"gate_up_proj.{pfx}_s0"], d[f"gate_up_proj.{pfx}_s"], d[f"down_proj.{pfx}_p"], d[f"down_proj.{pfx}_s0"], d[f"down_proj.{pfx}_s"], bits=bits))
    for pname, tensor in bf16_params.items():
        parts = pname.split(".")
        parent = get_module_by_path(model, ".".join(parts[:-1]))
        attr = parts[-1]
        if attr in parent._parameters:
            parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
        elif attr in parent._buffers:
            parent._buffers[attr] = tensor
        else:
            parent.register_buffer(attr, tensor, persistent=False)
    _reinit_nonpersistent_buffers(model, cfg, device)
    _check_zero_meta(model, device)
    gc.collect()
    torch.cuda.synchronize()
    print(f"[WarpBit v0.2 Qwen3-Omni-30B-A3B-T1.5 LOADED] {time.perf_counter()-t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.3f} GiB", flush=True)
    return model.eval()


def load_warpbit_qwen3_omni(ckpt_dir: str, device: str = "cuda", enable_audio_output: bool = True):
    ckpt = Path(ckpt_dir)
    if (ckpt / "warpbit_v6_moe_meta.json").exists():
        return _load_v6_qwen3_omni(ckpt, device=device)
    return _load_v02_qwen3_omni(ckpt, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--prompt", default="Hello! Please introduce yourself in one warm, natural sentence.")
    ap.add_argument("--audio-in", default="")
    ap.add_argument("--wav-out", default="/tmp/qwen3_omni_warpbit_out.wav")
    ap.add_argument("--speaker", default="Chelsie")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    processor = Qwen3OmniMoeProcessor.from_pretrained(args.ckpt_dir)
    model = load_warpbit_qwen3_omni(args.ckpt_dir)

    content = []
    if args.audio_in:
        content.append({"type": "audio", "audio": args.audio_in})
    content.append({"type": "text", "text": args.prompt})
    conv = [
        {"role": "system", "content": [{"type": "text", "text": "You are Qwen, a helpful, concise, natural voice assistant."}]},
        {"role": "user", "content": content},
    ]

    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios = None
    if args.audio_in:
        with wave.open(args.audio_in, "rb") as wf:
            nch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if nch > 1:
                wav = wav.reshape(-1, nch).mean(axis=-1)
        audios = [wav]
    inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True).to("cuda")
    for k, v in list(inputs.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inputs[k] = v.to(torch.bfloat16)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        text_ids, audio = model.generate(
            **inputs,
            speaker=args.speaker,
            thinker_max_new_tokens=args.max_new_tokens,
            return_audio=True,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    in_len = inputs["input_ids"].shape[1]
    gen_ids = text_ids[:, in_len:]
    out_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    print(f"\n[TEXT OUT] ({gen_ids.shape[1]} toks in {dt:.2f}s | Peak VRAM={peak_gb:.3f} GiB):\n{out_text}", flush=True)
    if audio is not None:
        wav_np = np.clip(audio.reshape(-1).detach().cpu().float().numpy(), -1.0, 1.0)
        pcm16 = (wav_np * 32767.0).astype(np.int16)
        with wave.open(args.wav_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm16.tobytes())
        dur = len(wav_np) / 24000.0
        rtf = dt / max(dur, 1e-6)
        print(f"[AUDIO OUT] Saved {args.wav_out} ({dur:.2f}s @ 24kHz | total_s={dt:.2f}s | E2E_RTF={rtf:.2f} | Peak VRAM={peak_gb:.3f} GiB)", flush=True)


if __name__ == "__main__":
    main()
