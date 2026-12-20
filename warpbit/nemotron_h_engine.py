"""WarpBit v0.9 Hybrid Mamba-2 + Attention + MoE Engine for Nemotron-H (e.g. Nemotron-Cascade-3-30B-A3B).

Supports both consumer and flagship SKUs with zero architecture drift:
  - 12 GB Consumer SKU (`~10.5 GiB` VRAM):
      * Zero-Copy Pinned-Host Cone-Decentered Q4 `embed_tokens` (0.00 GiB GPU VRAM, L2-D1-001)
      * WarpBit H4 (`4.125 b/w`) Mamba-2 projections, Attention projections, Shared Experts, and `lm_head`
      * Lossless BF16/FP32 Mamba `conv1d`, `A_log`, `D`, `dt_bias`, Norms, and MoE Top-K Routers
      * WarpBit v0.9 `256S 2.50b` Routed MoE Experts with fused single-launch `launch_f2_256s_2p5_moe_b1`
  - 24 GB Flagship Lossless SKU (`~17.0 GiB` VRAM):
      * Zero-Copy Pinned-Host Cone-Decentered Q4 `embed_tokens` (0.00 GiB GPU VRAM)
      * 100% Lossless BF16 Mamba-2, Attention, Shared Experts, Norms, and Routers
      * WarpBit H4 (`4.125 b/w`) Routed MoE Experts and `lm_head`

Also supports both:
  - `public` mode (`.safetensors` bundles for HF/ModelScope release)
  - `vault_v2_aead` mode (`.wbv2` ChaCha20-Poly1305 AEAD bundles + per-matrix keyed Rand-Sign H_128)
"""

from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from warpbit.kernels import get_f2_256s_lib, get_h4_lib, get_nemotron_lib, get_zc_lib
from warpbit.vault_v2 import VaultKeyV2


def _ensure_mamba_rmsnorm_shim() -> None:
    """Provide an exact pure-PyTorch `mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn` fallback
    if `mamba_ssm` is not installed, so Nemotron-H runs out of the box on CUDA 13 / Windows / Linux
    without compiling mamba-ssm from source. Uses real Triton `mamba_ssm` whenever available.
    """
    try:
        from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn  # noqa: F401
        return
    except ImportError:
        pass

    def rmsnorm_fn(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        eps: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = False,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        if z is not None and not norm_before_gate:
            xf = xf * F.silu(z.float())
        if group_size is not None and group_size > 0 and xf.shape[-1] > group_size:
            orig_shape = xf.shape
            xg = xf.view(*orig_shape[:-1], -1, group_size)
            rstd = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
            xf = (xg * rstd).view(*orig_shape)
        else:
            rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            xf = xf * rstd
        xf = xf * weight.float()
        if bias is not None:
            xf = xf + bias.float()
        if z is not None and norm_before_gate:
            xf = xf * F.silu(z.float())
        return xf.to(orig_dtype)

    import importlib.machinery
    for mod_name in (
        "mamba_ssm",
        "mamba_ssm.ops",
        "mamba_ssm.ops.triton",
        "mamba_ssm.ops.triton.layernorm_gated",
    ):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
            sys.modules[mod_name] = m
    sys.modules["mamba_ssm"].ops = sys.modules["mamba_ssm.ops"]
    sys.modules["mamba_ssm.ops"].triton = sys.modules["mamba_ssm.ops.triton"]
    sys.modules["mamba_ssm.ops.triton"].layernorm_gated = sys.modules["mamba_ssm.ops.triton.layernorm_gated"]
    sys.modules["mamba_ssm.ops.triton.layernorm_gated"].rmsnorm_fn = rmsnorm_fn


def _rot_fp16(
    lh4,
    x_fp16: torch.Tensor,
    rot_masks: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    """Apply Rand-Sign H_128 (or VaultKey v2 per-matrix keyed Rand-Sign H_128) on [M, K_pad] FP16."""
    m, k = int(x_fp16.size(0)), int(x_fp16.size(1))
    out = torch.empty_like(x_fp16)
    st = torch.cuda.current_stream().cuda_stream
    if rot_masks is not None:
        lh4.launch_h4_randh128_keyed_fp16(
            x_fp16.data_ptr(), out.data_ptr(), m, k,
            rot_masks[0], rot_masks[1], rot_masks[2], rot_masks[3], st,
        )
    else:
        lh4.launch_h4_randh128_fp16(x_fp16.data_ptr(), out.data_ptr(), m, k, st)
    return out


class WarpBitConeEmbed(nn.Module):
    """Zero-Copy Pinned-Host Q4 Embedding with L2-D1-001 Anisotropic Cone Decentering (0.00 GiB GPU VRAM)."""

    def __init__(
        self,
        qr_cpu: torch.Tensor,
        s_cpu: torch.Tensor,
        cone_mu: torch.Tensor | None,
        out_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        device = torch.device(device)
        self.lh4 = get_h4_lib()
        self.lzc = get_zc_lib()
        qr_c = qr_cpu.contiguous()
        s_c = s_cpu.contiguous()
        self.vocab_size = int(qr_c.size(0))
        self.hidden_size = int(qr_c.size(1)) * 2
        self.out_dtype = out_dtype
        self.qr_dev = self.lzc.zc_alloc_and_copy_mapped(qr_c.data_ptr(), qr_c.nbytes)
        self.s_dev = self.lzc.zc_alloc_and_copy_mapped(s_c.data_ptr(), s_c.nbytes)
        if cone_mu is not None:
            self.register_buffer("cone_mu", cone_mu.to(device=device, dtype=torch.float16).contiguous(), persistent=False)
        else:
            self.cone_mu = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        ids = input_ids.reshape(-1).to(device="cuda", dtype=torch.int64).contiguous()
        n_tok = int(ids.numel())
        out_f16 = torch.empty((n_tok, self.hidden_size), device="cuda", dtype=torch.float16)
        st = torch.cuda.current_stream().cuda_stream
        if self.cone_mu is not None:
            self.lh4.launch_h4_embed_decentered_fp16(
                self.qr_dev, self.s_dev, self.cone_mu.data_ptr(),
                ids.data_ptr(), out_f16.data_ptr(), n_tok, self.hidden_size, self.vocab_size, st,
            )
        else:
            self.lh4.launch_h4_embed_fp16(
                self.qr_dev, self.s_dev, ids.data_ptr(), out_f16.data_ptr(),
                n_tok, self.hidden_size, self.vocab_size, st,
            )
        return out_f16.to(self.out_dtype).view(*orig_shape, self.hidden_size)


class WarpBitH4Linear(nn.Module):
    """WarpBit H4 (4.125 b/w) drop-in Linear with automatic non-128 K zero-padding & VaultKey v2 support."""

    def __init__(
        self,
        qt: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        shared_scratch: dict[str, torch.Tensor],
        rot_masks: tuple[int, int, int, int] | None = None,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.lh4 = get_h4_lib()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.k_pad = int(scales.size(1)) * 128
        self.rot_masks = rot_masks
        self._scratch = shared_scratch
        self.register_buffer("qt", qt.cuda().contiguous(), persistent=False)
        self.register_buffer("scales", scales.cuda().contiguous(), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.cuda().contiguous(), persistent=False)
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        """Compatibility shim for HF modeling code that inspects `self.lm_head.weight.dtype`."""
        return self.scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        m = int(x2d.size(0))
        x_f16 = x2d.to(torch.float16).contiguous()
        if self.k_pad > self.in_features:
            x_f16 = F.pad(x_f16, (0, self.k_pad - self.in_features))
        x_rot = _rot_fp16(self.lh4, x_f16, self.rot_masks)
        st = torch.cuda.current_stream().cuda_stream

        if m <= 8:
            y = torch.empty((m, self.out_features), device=x.device, dtype=torch.float16)
            tmp = self._scratch["tmp_f32"]
            sp, warps, rt = (1, 8, 2) if self.out_features >= 30000 else (1, 4, 1)
            self.lh4.launch_h4_project_fp16(
                self.qt.data_ptr(), self.scales.data_ptr(), x_rot.data_ptr(),
                y.data_ptr(), tmp.data_ptr(), self.out_features, self.k_pad, m, sp, warps, rt, st,
            )
        else:
            buf = self._scratch["prefill_buf"]
            chunk = (buf.numel() // self.k_pad // 16) * 16
            if chunk >= self.out_features:
                w = buf[: self.out_features * self.k_pad].view(self.out_features, self.k_pad)
                self.lh4.launch_h4_decode_from_tiled_fp16(
                    self.qt.data_ptr(), self.scales.data_ptr(), w.data_ptr(), self.out_features, self.k_pad, st,
                )
                y = F.linear(x_rot, w)
            else:
                qt_rt = self.qt.view(self.out_features // 16, -1)
                y = torch.empty((m, self.out_features), device=x.device, dtype=torch.float16)
                for r0 in range(0, self.out_features, chunk):
                    rc = min(chunk, self.out_features - r0)
                    w = buf[: rc * self.k_pad].view(rc, self.k_pad)
                    self.lh4.launch_h4_decode_from_tiled_fp16(
                        qt_rt[r0 // 16 : (r0 + rc) // 16].data_ptr(),
                        self.scales[r0 : r0 + rc].data_ptr(),
                        w.data_ptr(), rc, self.k_pad, st,
                    )
                    y[:, r0 : r0 + rc] = F.linear(x_rot, w)

        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        return y.to(orig_dtype).view(*orig_shape, self.out_features)


class WarpBitH4MoE(nn.Module):
    """Stacked 128-Expert WarpBit H4 (`4.125 b/w`) MoE module for 24 GB Flagship Lossless Nemotron-H."""

    def __init__(
        self,
        up_qt: torch.Tensor,      # [E, inter//16, hidden//128, 2, 32, 4]
        up_s: torch.Tensor,       # [E, inter, hidden//128]
        dn_qt: torch.Tensor,      # [E, hidden//16, inter_pad//128, 2, 32, 4]
        dn_s: torch.Tensor,       # [E, hidden, inter_pad//128]
        hidden_size: int,
        inter_size: int,
        shared_scratch: dict[str, torch.Tensor],
        up_rot_masks: tuple[int, int, int, int] | None = None,
        dn_rot_masks: tuple[int, int, int, int] | None = None,
    ):
        super().__init__()
        self.lh4 = get_h4_lib()
        self.n_experts = int(up_qt.size(0))
        self.hidden_size = int(hidden_size)
        self.inter_size = int(inter_size)
        self.up_k_pad = int(up_s.size(2)) * 128
        self.dn_k_pad = int(dn_s.size(2)) * 128
        self.up_rot_masks = up_rot_masks
        self.dn_rot_masks = dn_rot_masks
        self._scratch = shared_scratch
        self.register_buffer("up_qt", up_qt.cuda().contiguous(), persistent=False)
        self.register_buffer("up_s", up_s.cuda().contiguous(), persistent=False)
        self.register_buffer("dn_qt", dn_qt.cuda().contiguous(), persistent=False)
        self.register_buffer("dn_s", dn_s.cuda().contiguous(), persistent=False)
        self._up_qt_stride = self.up_qt[0].numel() * self.up_qt.element_size()
        self._up_s_stride = self.up_s[0].numel() * self.up_s.element_size()
        self._dn_qt_stride = self.dn_qt[0].numel() * self.dn_qt.element_size()
        self._dn_s_stride = self.dn_s[0].numel() * self.dn_s.element_size()

    def forward_moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        n_tok = int(hidden_states.size(0))
        top_k = int(topk_indices.size(1))
        st = torch.cuda.current_stream().cuda_stream
        x_f16 = hidden_states.to(torch.float16).contiguous()
        if self.up_k_pad > self.hidden_size:
            x_f16 = F.pad(x_f16, (0, self.up_k_pad - self.hidden_size))
        x_rot = _rot_fp16(self.lh4, x_f16, self.up_rot_masks)

        if n_tok == 1:
            e_ids = topk_indices[0].tolist()
            y_up = torch.empty((top_k, self.inter_size), device=hidden_states.device, dtype=torch.float16)
            tmp = self._scratch["tmp_f32"]
            u_qt0, u_s0 = self.up_qt.data_ptr(), self.up_s.data_ptr()
            for slot, e in enumerate(e_ids):
                self.lh4.launch_h4_project_fp16(
                    u_qt0 + e * self._up_qt_stride, u_s0 + e * self._up_s_stride,
                    x_rot.data_ptr(), y_up[slot : slot + 1].data_ptr(), tmp.data_ptr(),
                    self.inter_size, self.up_k_pad, 1, 1, 4, 1, st,
                )
            act = F.relu(y_up.float()).square().to(torch.float16)
            if self.dn_k_pad > self.inter_size:
                act = F.pad(act, (0, self.dn_k_pad - self.inter_size))
            act_rot = _rot_fp16(self.lh4, act, self.dn_rot_masks)
            y_dn = torch.empty((top_k, self.hidden_size), device=hidden_states.device, dtype=torch.float16)
            d_qt0, d_s0 = self.dn_qt.data_ptr(), self.dn_s.data_ptr()
            for slot, e in enumerate(e_ids):
                self.lh4.launch_h4_project_fp16(
                    d_qt0 + e * self._dn_qt_stride, d_s0 + e * self._dn_s_stride,
                    act_rot[slot : slot + 1].data_ptr(), y_dn[slot : slot + 1].data_ptr(), tmp.data_ptr(),
                    self.hidden_size, self.dn_k_pad, 1, 1, 4, 1, st,
                )
            out = (y_dn.float() * topk_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True)
            return out.to(orig_dtype)

        # Prefill / batched tokens: decode only active experts into scratch buffer + cuBLAS
        out = torch.zeros((n_tok, self.hidden_size), device=hidden_states.device, dtype=torch.float32)
        buf = self._scratch["prefill_buf"]
        w_up = buf[: self.inter_size * self.up_k_pad].view(self.inter_size, self.up_k_pad)
        w_dn = buf[: self.hidden_size * self.dn_k_pad].view(self.hidden_size, self.dn_k_pad)
        u_qt0, u_s0 = self.up_qt.data_ptr(), self.up_s.data_ptr()
        d_qt0, d_s0 = self.dn_qt.data_ptr(), self.dn_s.data_ptr()

        flat_e = topk_indices.reshape(-1)
        flat_w = topk_weights.reshape(-1).float()
        tok_idx = torch.arange(n_tok, device=hidden_states.device).unsqueeze(1).expand(n_tok, top_k).reshape(-1)
        order = torch.argsort(flat_e)
        e_sorted = flat_e[order]
        t_sorted = tok_idx[order]
        w_sorted = flat_w[order]
        uniq_e, counts = torch.unique_consecutive(e_sorted, return_counts=True)
        offsets = 0
        for e, cnt in zip(uniq_e.tolist(), counts.tolist(), strict=True):
            t_e = t_sorted[offsets : offsets + cnt]
            w_e = w_sorted[offsets : offsets + cnt]
            offsets += cnt
            self.lh4.launch_h4_decode_from_tiled_fp16(
                u_qt0 + e * self._up_qt_stride, u_s0 + e * self._up_s_stride,
                w_up.data_ptr(), self.inter_size, self.up_k_pad, st,
            )
            y_up = F.linear(x_rot.index_select(0, t_e), w_up)
            act = F.relu(y_up.float()).square().to(torch.float16)
            if self.dn_k_pad > self.inter_size:
                act = F.pad(act, (0, self.dn_k_pad - self.inter_size))
            act_rot = _rot_fp16(self.lh4, act, self.dn_rot_masks)
            self.lh4.launch_h4_decode_from_tiled_fp16(
                d_qt0 + e * self._dn_qt_stride, d_s0 + e * self._dn_s_stride,
                w_dn.data_ptr(), self.hidden_size, self.dn_k_pad, st,
            )
            y_dn = F.linear(act_rot, w_dn).float() * w_e.unsqueeze(-1)
            out.index_add_(0, t_e, y_dn)
        return out.to(orig_dtype)


class WarpBit256SMoE(nn.Module):
    """Stacked Routed MoE module supporting BOTH WarpBit v0.9 256S `2.00b` (q1=None) and `2.50b` (q1!=None).

    B=1 decode runs ALL top-K experts in TWO fused single-launch CUDA/HIP kernels
    (`launch_f2_256s_2b_moe_b1` or `launch_f2_256s_2p5_moe_b1`).
    """

    def __init__(
        self,
        up_q4: torch.Tensor,            # [E, inter//16, up_k_pad//256, 2, 32, 4]
        up_q1: torch.Tensor | None,     # [E, inter//16, up_k_pad//256, 2, 32] (None for 2.00b)
        up_s: torch.Tensor,             # [E, inter, up_k_pad//128]
        dn_q4: torch.Tensor,            # [E, hidden//16, dn_k_pad//256, 2, 32, 4]
        dn_q1: torch.Tensor | None,     # [E, hidden//16, dn_k_pad//256, 2, 32] (None for 2.00b)
        dn_s: torch.Tensor,             # [E, hidden, dn_k_pad//128]
        hidden_size: int,
        inter_size: int,
        shared_scratch: dict[str, torch.Tensor],
        up_rot_masks: tuple[int, int, int, int] | None = None,
        dn_rot_masks: tuple[int, int, int, int] | None = None,
    ):
        super().__init__()
        self.lh4 = get_h4_lib()
        self.ld = get_f2_256s_lib()
        self.is_2b = up_q1 is None
        self.n_experts = int(up_q4.size(0))
        self.hidden_size = int(hidden_size)
        self.inter_size = int(inter_size)
        self.up_k_pad = int(up_s.size(2)) * 128
        self.dn_k_pad = int(dn_s.size(2)) * 128
        self.up_rot_masks = up_rot_masks
        self.dn_rot_masks = dn_rot_masks
        self._scratch = shared_scratch
        self.register_buffer("up_q4", up_q4.cuda().contiguous(), persistent=False)
        self.register_buffer("up_s", up_s.cuda().contiguous(), persistent=False)
        self.register_buffer("dn_q4", dn_q4.cuda().contiguous(), persistent=False)
        self.register_buffer("dn_s", dn_s.cuda().contiguous(), persistent=False)
        self._up_q4_stride = self.up_q4[0].numel() * self.up_q4.element_size()
        self._up_s_stride = self.up_s[0].numel() * self.up_s.element_size()
        self._dn_q4_stride = self.dn_q4[0].numel() * self.dn_q4.element_size()
        self._dn_s_stride = self.dn_s[0].numel() * self.dn_s.element_size()
        if not self.is_2b:
            assert up_q1 is not None and dn_q1 is not None
            self.register_buffer("up_q1", up_q1.cuda().contiguous(), persistent=False)
            self.register_buffer("dn_q1", dn_q1.cuda().contiguous(), persistent=False)
            self._up_q1_stride = self.up_q1[0].numel() * self.up_q1.element_size()
            self._dn_q1_stride = self.dn_q1[0].numel() * self.dn_q1.element_size()
        else:
            self.up_q1 = None
            self.dn_q1 = None
            self._up_q1_stride = 0
            self._dn_q1_stride = 0

    def forward_moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        n_tok = int(hidden_states.size(0))
        top_k = int(topk_indices.size(1))
        st = torch.cuda.current_stream().cuda_stream
        x_f16 = hidden_states.to(torch.float16).contiguous()
        if self.up_k_pad > self.hidden_size:
            x_f16 = F.pad(x_f16, (0, self.up_k_pad - self.hidden_size))
        x_rot = _rot_fp16(self.lh4, x_f16, self.up_rot_masks)

        if n_tok == 1:
            top_ids = topk_indices[0].to(torch.int64).contiguous()
            y_up = torch.empty((top_k, self.inter_size), device=hidden_states.device, dtype=torch.float16)
            if self.is_2b:
                self.ld.launch_f2_256s_2b_moe_b1(
                    self.up_q4.data_ptr(), self.up_s.data_ptr(),
                    x_rot.data_ptr(), top_ids.data_ptr(), y_up.data_ptr(),
                    self.inter_size, self.up_k_pad, top_k, 0, 75, st,
                )
            else:
                self.ld.launch_f2_256s_2p5_moe_b1(
                    self.up_q4.data_ptr(), self.up_q1.data_ptr(), self.up_s.data_ptr(),
                    x_rot.data_ptr(), top_ids.data_ptr(), y_up.data_ptr(),
                    self.inter_size, self.up_k_pad, top_k, 0, 75, st,
                )
            act = F.relu(y_up.float()).square().to(torch.float16)
            if self.dn_k_pad > self.inter_size:
                act = F.pad(act, (0, self.dn_k_pad - self.inter_size))
            act_rot = _rot_fp16(self.lh4, act, self.dn_rot_masks)
            y_dn = torch.empty((top_k, self.hidden_size), device=hidden_states.device, dtype=torch.float16)
            if self.is_2b:
                self.ld.launch_f2_256s_2b_moe_b1(
                    self.dn_q4.data_ptr(), self.dn_s.data_ptr(),
                    act_rot.data_ptr(), top_ids.data_ptr(), y_dn.data_ptr(),
                    self.hidden_size, self.dn_k_pad, top_k, 1, 75, st,
                )
            else:
                self.ld.launch_f2_256s_2p5_moe_b1(
                    self.dn_q4.data_ptr(), self.dn_q1.data_ptr(), self.dn_s.data_ptr(),
                    act_rot.data_ptr(), top_ids.data_ptr(), y_dn.data_ptr(),
                    self.hidden_size, self.dn_k_pad, top_k, 1, 75, st,
                )
            out = (y_dn.float() * topk_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True)
            return out.to(orig_dtype)

        # Prefill / batched tokens: decode only active experts via 256S row decoder + cuBLAS
        out = torch.zeros((n_tok, self.hidden_size), device=hidden_states.device, dtype=torch.float32)
        buf = self._scratch["prefill_buf"]
        w_up = buf[: self.inter_size * self.up_k_pad].view(self.inter_size, self.up_k_pad)
        w_dn = buf[: self.hidden_size * self.dn_k_pad].view(self.hidden_size, self.dn_k_pad)
        uq4_0, us_0 = self.up_q4.data_ptr(), self.up_s.data_ptr()
        dq4_0, ds_0 = self.dn_q4.data_ptr(), self.dn_s.data_ptr()
        uq1_0 = self.up_q1.data_ptr() if not self.is_2b else 0
        dq1_0 = self.dn_q1.data_ptr() if not self.is_2b else 0

        flat_e = topk_indices.reshape(-1)
        flat_w = topk_weights.reshape(-1).float()
        tok_idx = torch.arange(n_tok, device=hidden_states.device).unsqueeze(1).expand(n_tok, top_k).reshape(-1)
        order = torch.argsort(flat_e)
        e_sorted = flat_e[order]
        t_sorted = tok_idx[order]
        w_sorted = flat_w[order]
        uniq_e, counts = torch.unique_consecutive(e_sorted, return_counts=True)
        offsets = 0
        for e, cnt in zip(uniq_e.tolist(), counts.tolist(), strict=True):
            t_e = t_sorted[offsets : offsets + cnt]
            w_e = w_sorted[offsets : offsets + cnt]
            offsets += cnt
            if self.is_2b:
                self.ld.launch_decode_256s_2b_rows(
                    uq4_0 + e * self._up_q4_stride, us_0 + e * self._up_s_stride,
                    w_up.data_ptr(), 0, self.inter_size, self.up_k_pad, st,
                )
            else:
                self.ld.launch_decode_256s_2p5_rows(
                    uq4_0 + e * self._up_q4_stride, uq1_0 + e * self._up_q1_stride, us_0 + e * self._up_s_stride,
                    w_up.data_ptr(), 0, self.inter_size, self.up_k_pad, st,
                )
            y_up = F.linear(x_rot.index_select(0, t_e), w_up)
            act = F.relu(y_up.float()).square().to(torch.float16)
            if self.dn_k_pad > self.inter_size:
                act = F.pad(act, (0, self.dn_k_pad - self.inter_size))
            act_rot = _rot_fp16(self.lh4, act, self.dn_rot_masks)
            if self.is_2b:
                self.ld.launch_decode_256s_2b_rows(
                    dq4_0 + e * self._dn_q4_stride, ds_0 + e * self._dn_s_stride,
                    w_dn.data_ptr(), 0, self.hidden_size, self.dn_k_pad, st,
                )
            else:
                self.ld.launch_decode_256s_2p5_rows(
                    dq4_0 + e * self._dn_q4_stride, dq1_0 + e * self._dn_q1_stride, ds_0 + e * self._dn_s_stride,
                    w_dn.data_ptr(), 0, self.hidden_size, self.dn_k_pad, st,
                )
            y_dn = F.linear(act_rot, w_dn).float() * w_e.unsqueeze(-1)
            out.index_add_(0, t_e, y_dn)
        return out.to(orig_dtype)


class _WarpBitNemotronMOEWrapper(nn.Module):
    """Drop-in replacement for NemotronHMOE keeping exact HF router + shared_experts semantics."""

    def __init__(self, gate: nn.Module, shared_experts: nn.Module, routed_moe: WarpBitH4MoE | WarpBit256SMoE):
        super().__init__()
        self.gate = gate
        self.shared_experts = shared_experts
        self.routed_moe = routed_moe

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        h2d = hidden_states.view(-1, hidden_states.shape[-1])
        out = self.routed_moe.forward_moe(h2d, topk_indices, topk_weights).view(*orig_shape)
        return out + self.shared_experts(residuals)


class _DeviceList(list):
    """List of per-layer cache tensors exposing `.device` & `.zero_()` for upstream NemotronH compatibility."""

    @property
    def device(self) -> torch.device:
        for t in self:
            if isinstance(t, torch.Tensor):
                return t.device
        return torch.device("cuda")

    def zero_(self):
        for t in self:
            if isinstance(t, torch.Tensor):
                t.zero_()
        return self


def _patch_hybrid_cache_methods(model: nn.Module) -> None:
    """Fix 3 upstream bugs in NVIDIA's modeling_nemotron_h.py:
      1) L249/252/256/563: `self.conv_states.device` / `self.ssm_states.device` on Python lists.
      2) L194: `transformer_layers` mistakenly includes MoE ('E') layers instead of only Attention ('*').
      3) L782: `NemotronHDecoderLayer.forward` omits `past_key_value=cache_params` for attention blocks!
    """
    mod = sys.modules.get(model.__class__.__module__)
    cache_cls = getattr(mod, "HybridMambaAttentionDynamicCache", None) if mod is not None else None
    if cache_cls is not None and not getattr(cache_cls, "_warpbit_patched", False):
        orig_init = cache_cls.__init__

        def _wrapped_init(self, config, *args, **kwargs):
            orig_init(self, config, *args, **kwargs)
            if isinstance(self.conv_states, list) and not isinstance(self.conv_states, _DeviceList):
                self.conv_states = _DeviceList(self.conv_states)
            if isinstance(self.ssm_states, list) and not isinstance(self.ssm_states, _DeviceList):
                self.ssm_states = _DeviceList(self.ssm_states)
            self.transformer_layers = [
                i for i, ch in enumerate(config.hybrid_override_pattern) if ch == "*"
            ]

        cache_cls.__init__ = _wrapped_init
        cache_cls._warpbit_patched = True

    # Patch NemotronHDecoderLayer.forward so attention blocks actually receive past_key_value=cache_params!
    layer_cls = model.backbone.layers[0].__class__
    if not getattr(layer_cls, "_warpbit_attn_cache_patched", False):
        def _fixed_layer_forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
            residual = hidden_states
            hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
            if self.block_type == "mamba":
                hidden_states = self.mixer(
                    hidden_states, cache_params=cache_params, cache_position=cache_position
                )
            elif self.block_type == "attention":
                out = self.mixer(
                    hidden_states,
                    attention_mask=attention_mask,
                    past_key_value=cache_params,
                    use_cache=(cache_params is not None),
                    cache_position=cache_position,
                )
                hidden_states = out[0]
            elif self.block_type in ("mlp", "moe"):
                hidden_states = self.mixer(hidden_states)
            else:
                raise ValueError(f"Invalid block_type: {self.block_type}")
            return residual + hidden_states

        layer_cls.forward = _fixed_layer_forward
        layer_cls._warpbit_attn_cache_patched = True


def _patch_mamba2_lowmem_forward(mixer: nn.Module) -> None:
    """Replace 6D broadcast allocations in NemotronHMamba2Mixer.torch_forward with exact torch.einsum.

    NVIDIA's naive pure-PyTorch fallback allocates ~8 GiB at seq_len=2048 via `C[:,:,:,None]*B[:,:,None]`.
    Using mathematically identical `torch.einsum` cuts scratch VRAM to <32 MiB (~250x smaller, ~20x faster)
    so 12 GB GPUs (RTX 3060 / 4070) run 2048+ prefill with zero OOM and zero mamba-ssm build dependencies.
    """
    mod = sys.modules[mixer.__class__.__module__]
    pad_tensor_by_size = mod.pad_tensor_by_size
    reshape_into_chunks = mod.reshape_into_chunks
    segment_sum = mod.segment_sum
    orig_torch_forward = mixer.torch_forward

    def _lowmem_torch_forward(input_states, cache_params=None, cache_position=None, attention_mask=None):
        batch_size, seq_len, _ = input_states.shape
        # For B=1 cached step (seq_len == 1 with cache), original path is already O(1) tiny memory
        if cache_params is not None and cache_position is not None and cache_position[0] > 0 and seq_len == 1:
            return orig_torch_forward(input_states, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask)

        dtype = input_states.dtype
        projected_states = mixer.in_proj(input_states)
        d_mlp = (
            projected_states.shape[-1]
            - 2 * mixer.intermediate_size
            - 2 * mixer.n_groups * mixer.ssm_state_size
            - mixer.num_heads
        ) // 2
        _, _, gate, hidden_states_B_C, dt = projected_states.split(
            [d_mlp, d_mlp, mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1
        )
        if cache_params is not None:
            hidden_states_B_C_transposed = hidden_states_B_C.transpose(1, 2)
            conv_states = F.pad(hidden_states_B_C_transposed, (mixer.conv_kernel_size - hidden_states_B_C_transposed.shape[-1], 0))
            cache_params.update_conv_state(layer_idx=mixer.layer_idx, new_conv_state=conv_states, cache_init=True)
        hidden_states_B_C = mixer.act(mixer.conv1d(hidden_states_B_C.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        if attention_mask is not None:
            hidden_states_B_C = hidden_states_B_C * attention_mask[:, :, None]
        hidden_states, B, C = torch.split(
            hidden_states_B_C,
            [mixer.intermediate_size, mixer.n_groups * mixer.ssm_state_size, mixer.n_groups * mixer.ssm_state_size],
            dim=-1,
        )
        A = -torch.exp(mixer.A_log.float())
        dt = F.softplus(dt + mixer.dt_bias)
        dt = torch.clamp(dt, mixer.time_step_limit[0], mixer.time_step_limit[1])
        hidden_states = hidden_states.reshape(batch_size, seq_len, -1, mixer.head_dim).float()
        B = B.reshape(batch_size, seq_len, -1, mixer.ssm_state_size).float()
        C = C.reshape(batch_size, seq_len, -1, mixer.ssm_state_size).float()
        # Fix upstream NVIDIA modeling_nemotron_h.py:626 bug (repeat -> repeat_interleave across contiguous head groups!)
        B = B.repeat_interleave(mixer.num_heads // mixer.n_groups, dim=2)
        C = C.repeat_interleave(mixer.num_heads // mixer.n_groups, dim=2)
        pad_size = (mixer.chunk_size - seq_len % mixer.chunk_size) % mixer.chunk_size
        D_residual = mixer.D[..., None] * pad_tensor_by_size(hidden_states, pad_size)
        hidden_states = hidden_states * dt[..., None]
        A = A.to(hidden_states.dtype) * dt
        hidden_states, A, B, C = [reshape_into_chunks(t, pad_size, mixer.chunk_size) for t in (hidden_states, A, B, C)]
        A = A.permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)
        L = torch.exp(segment_sum(A))

        # Exact low-memory einsum contractions (bit-equivalent to 6D broadcast, 250x less VRAM!)
        G = torch.einsum("bclhn,bcshn->bclsh", C, B)
        M = G * L.permute(0, 2, 3, 4, 1)
        Y_diag = torch.einsum("bclsh,bcshp->bclhp", M, hidden_states)

        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        B_decay = B * decay_states.permute(0, -2, -1, 1)[..., None]
        states = torch.einsum("bclhn,bclhp->bchpn", B_decay, hidden_states)

        if cache_params is not None and cache_position is not None and cache_position[0] > 0:
            previous_states = cache_params.ssm_states[mixer.layer_idx][:, None, ...].to(device=states.device)
        else:
            previous_states = torch.zeros_like(states[:, :1])
        states = torch.cat([previous_states, states], dim=1)
        decay_chunk = torch.exp(segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).transpose(1, 3)
        new_states = torch.einsum("bczh,bchpn->bzhpn", decay_chunk, states)
        states, ssm_state = new_states[:, :-1], new_states[:, -1]

        state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1)
        Y_off = torch.einsum("bclhn,bchpn->bclhp", C, states) * state_decay_out[..., None]

        y = (Y_diag + Y_off).reshape(batch_size, -1, mixer.num_heads, mixer.head_dim) + D_residual
        if pad_size > 0:
            y = y[:, :seq_len, :, :]
        y = y.reshape(batch_size, seq_len, -1)
        if ssm_state is not None and cache_params is not None:
            cache_params.update_ssm_state(layer_idx=mixer.layer_idx, new_ssm_state=ssm_state)
        scan_output = mixer.norm(y, gate)
        return mixer.out_proj(scan_output.to(dtype))

    mixer.torch_forward = _lowmem_torch_forward


def _set_submodule_param(mod: nn.Module, name: str, tensor: torch.Tensor, device: torch.device) -> None:
    parts = name.split(".")
    cur = mod
    for p in parts[:-1]:
        cur = getattr(cur, p)
    leaf = parts[-1]
    t_gpu = tensor.to(device=device)
    if leaf in cur._buffers:
        cur._buffers[leaf] = t_gpu
    elif leaf in cur._parameters:
        cur._parameters[leaf] = nn.Parameter(t_gpu, requires_grad=False)
    else:
        setattr(cur, leaf, nn.Parameter(t_gpu, requires_grad=False))


def load_warpbit_nemotron_h(
    model_dir: str | Path,
    device: str | torch.device = "cuda",
    passphrase: str | None = None,
    raw_key_32b: bytes | None = None,
    vault_key: VaultKeyV2 | None = None,
) -> tuple[nn.Module, Any, dict]:
    """Load a WarpBit v0.9 quantized Nemotron-H (12G or 24G SKU, public or VaultKey v2 AEAD) onto GPU."""
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    dev = torch.device(device)

    manifest_p = model_dir / "vault_v2_manifest.json"
    vk = vault_key
    if vk is None and manifest_p.exists():
        vk = VaultKeyV2.unlock_from_manifest(model_dir, passphrase=passphrase, raw_key_32b=raw_key_32b)
    use_aead = bool(vk is not None and vk.mode == "vault_v2_aead")

    def _load_bundle(rel_stem: str) -> dict[str, torch.Tensor]:
        wbv2_p = model_dir / f"{rel_stem}.wbv2"
        st_p = model_dir / f"{rel_stem}.safetensors"
        if use_aead:
            assert vk is not None
            if not wbv2_p.exists():
                from warpbit.vault_v2 import VaultTamperError
                raise VaultTamperError(
                    f"AEAD downgrade rejected: expected encrypted bundle '{rel_stem}.wbv2' in vault_v2_aead mode."
                )
            return vk.load_encrypted_tensors(wbv2_p, file_tag=rel_stem)
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out

    meta = json.loads((model_dir / "warpbit_nemotron_meta.json").read_text(encoding="utf-8"))
    if vk is not None:
        k0, k1, k2, k3 = vk.derive_codebook_keys_v2("global_256s_v1compat")
        get_f2_256s_lib().f2_256s_set_vault_keys(k0, k1, k2, k3)
    elif (model_dir / "vault_key_384b.json").exists():
        vk_raw = json.loads((model_dir / "vault_key_384b.json").read_text(encoding="utf-8"))
        dA, dB, dH = int(vk_raw["digest"][0]), int(vk_raw["digest"][1]), int(vk_raw["digest"][2])
        c_phi = vk_raw["c_phi"]
        get_f2_256s_lib().f2_256s_set_vault_keys(
            (int(c_phi[dA & 63]) & 0xFFFFFFFF) | 1,
            int(c_phi[dB & 63]) & 0xFFFFFFFF,
            int(c_phi[dH & 63]) & 0xFFFFFFFF,
            int(c_phi[(dA ^ dB ^ dH) & 63]) & 0xFFFFFFFF,
        )

    _ensure_mamba_rmsnorm_shim()
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    # Build model skeleton on meta device (0 bytes RAM/VRAM)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.eval()
    _patch_hybrid_cache_methods(model)

    hidden = int(config.hidden_size)
    vocab = int(config.vocab_size)
    inter_moe = int(config.moe_intermediate_size)
    n_layers = int(config.num_hidden_layers)
    pattern = str(config.hybrid_override_pattern)

    shared_scratch = {
        "tmp_f32": torch.empty((8 * max(vocab, 16384),), device=dev, dtype=torch.float32),
        "prefill_buf": torch.empty((max(10240 * 2688, 2688 * 4096, 4096 * 4096),), device=dev, dtype=torch.float16),
    }

    def _masks(tag: str) -> tuple[int, int, int, int] | None:
        return vk.derive_randh128_masks(tag) if vk is not None else None

    # 1. Zero-Copy Cone-Decentered Q4 embed_tokens
    emb_d = _load_bundle("embed_tokens_q4")
    model.backbone.embeddings = WarpBitConeEmbed(
        emb_d["embed_tokens.h4_qr"],
        emb_d["embed_tokens.h4_s"],
        emb_d.get("embed_tokens.cone_mu"),
        out_dtype=torch.bfloat16,
        device=dev,
    )
    del emb_d

    # 2. lm_head (H4) + backbone.norm_f
    lm_d = _load_bundle("lm_head_h4")
    model.lm_head = WarpBitH4Linear(
        lm_d["lm_head.h4_qt"], lm_d["lm_head.h4_s"], vocab, hidden,
        shared_scratch=shared_scratch, rot_masks=_masks("lm_head"),
    )
    _set_submodule_param(model.backbone, "norm_f.weight", lm_d["raw::backbone.norm_f.weight"], dev)
    del lm_d

    # 3. Stream all 52 hybrid layers
    for i in range(n_layers):
        ld = _load_bundle(f"layers/layer_{i:02d}")
        layer = model.backbone.layers[i]
        lp = f"backbone.layers.{i}"
        ltype = pattern[i]
        _set_submodule_param(layer, "norm.weight", ld[f"raw::{lp}.norm.weight"], dev)

        if ltype == "M":
            # Mamba-2 SSM layer
            for raw_k in ("mixer.A_log", "mixer.D", "mixer.conv1d.bias", "mixer.conv1d.weight", "mixer.dt_bias", "mixer.norm.weight"):
                fk = f"raw::{lp}.{raw_k}"
                if fk in ld:
                    _set_submodule_param(layer, raw_k, ld[fk], dev)
            for proj in ("in_proj", "out_proj"):
                qt_k = f"{lp}.mixer.{proj}.h4_qt"
                if qt_k in ld:
                    orig_lin = getattr(layer.mixer, proj)
                    setattr(
                        layer.mixer, proj,
                        WarpBitH4Linear(
                            ld[qt_k], ld[f"{lp}.mixer.{proj}.h4_s"],
                            orig_lin.out_features, orig_lin.in_features,
                            shared_scratch=shared_scratch, rot_masks=_masks(f"layer_{i}.mixer.{proj}"),
                        ),
                    )
                else:
                    _set_submodule_param(layer, f"mixer.{proj}.weight", ld[f"raw::{lp}.mixer.{proj}.weight"], dev)
            _patch_mamba2_lowmem_forward(layer.mixer)

        elif ltype == "*":
            # GQA Attention layer (NoPE)
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                qt_k = f"{lp}.mixer.{proj}.h4_qt"
                if qt_k in ld:
                    orig_lin = getattr(layer.mixer, proj)
                    setattr(
                        layer.mixer, proj,
                        WarpBitH4Linear(
                            ld[qt_k], ld[f"{lp}.mixer.{proj}.h4_s"],
                            orig_lin.out_features, orig_lin.in_features,
                            shared_scratch=shared_scratch, rot_masks=_masks(f"layer_{i}.mixer.{proj}"),
                        ),
                    )
                else:
                    _set_submodule_param(layer, f"mixer.{proj}.weight", ld[f"raw::{lp}.mixer.{proj}.weight"], dev)

        elif ltype == "E":
            # MoE layer: lossless router + shared experts (BF16 or H4) + stacked routed experts (H4 or 256S-2.5b)
            _set_submodule_param(layer.mixer, "gate.weight", ld[f"raw::{lp}.mixer.gate.weight"], dev)
            _set_submodule_param(layer.mixer, "gate.e_score_correction_bias", ld[f"raw::{lp}.mixer.gate.e_score_correction_bias"], dev)
            for proj in ("up_proj", "down_proj"):
                qt_k = f"{lp}.mixer.shared_experts.{proj}.h4_qt"
                if qt_k in ld:
                    orig_lin = getattr(layer.mixer.shared_experts, proj)
                    setattr(
                        layer.mixer.shared_experts, proj,
                        WarpBitH4Linear(
                            ld[qt_k], ld[f"{lp}.mixer.shared_experts.{proj}.h4_s"],
                            orig_lin.out_features, orig_lin.in_features,
                            shared_scratch=shared_scratch, rot_masks=_masks(f"layer_{i}.mixer.shared.{proj}"),
                        ),
                    )
                else:
                    _set_submodule_param(
                        layer.mixer, f"shared_experts.{proj}.weight",
                        ld[f"raw::{lp}.mixer.shared_experts.{proj}.weight"], dev,
                    )

            if f"{lp}.mixer.experts.up_proj.h4_qt" in ld:
                routed = WarpBitH4MoE(
                    ld[f"{lp}.mixer.experts.up_proj.h4_qt"], ld[f"{lp}.mixer.experts.up_proj.h4_s"],
                    ld[f"{lp}.mixer.experts.down_proj.h4_qt"], ld[f"{lp}.mixer.experts.down_proj.h4_s"],
                    hidden_size=hidden, inter_size=inter_moe, shared_scratch=shared_scratch,
                    up_rot_masks=_masks(f"layer_{i}.mixer.experts.up_proj"),
                    dn_rot_masks=_masks(f"layer_{i}.mixer.experts.down_proj"),
                )
            else:
                routed = WarpBit256SMoE(
                    ld[f"{lp}.mixer.experts.up_proj.dp_q4"], ld.get(f"{lp}.mixer.experts.up_proj.dp_q1"), ld[f"{lp}.mixer.experts.up_proj.dp_s"],
                    ld[f"{lp}.mixer.experts.down_proj.dp_q4"], ld.get(f"{lp}.mixer.experts.down_proj.dp_q1"), ld[f"{lp}.mixer.experts.down_proj.dp_s"],
                    hidden_size=hidden, inter_size=inter_moe, shared_scratch=shared_scratch,
                    up_rot_masks=_masks(f"layer_{i}.mixer.experts.up_proj"),
                    dn_rot_masks=_masks(f"layer_{i}.mixer.experts.down_proj"),
                )
            layer.mixer = _WarpBitNemotronMOEWrapper(layer.mixer.gate, layer.mixer.shared_experts, routed)
        del ld

    torch.cuda.synchronize()
    meta["runtime_load_s"] = round(time.perf_counter() - t0, 2)
    meta["runtime_vram_gib"] = round(torch.cuda.memory_allocated(dev) / (1024 ** 3), 3)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    return model, tokenizer, meta


class NemotronFastGraphDecoder:
    """Full-Model 52-Layer Static CUDA-Graph B=1 Decoder for WarpBit v0.9 Nemotron-H (12G & 24G SKUs).

    Replaces ~450 PyTorch ops/token + 23 CPU-GPU syncs with:
      - Fused `launch_mamba2_step_fused_bf16` (~19-25 us/layer, zero mamba-ssm)
      - Fused `launch_gqa_nope_decode_b1_bf16` (static KV cache, 6 layers)
      - Fused `launch_h4_moe_b1_fp16` (24G) / `launch_f2_256s_2p5_moe_b1` (12G) top-6 MoE
      - Single-launch `torch.cuda.CUDAGraph` covering ALL 52 layers + ConeEmbed + H4 lm_head!
    """

    def __init__(self, model: nn.Module, max_seq_len: int = 4096):
        self.model = model
        self.cfg = model.config
        self.dev = torch.device("cuda")
        self.lh4 = get_h4_lib()
        self.ld = get_f2_256s_lib()
        self.ln = get_nemotron_lib()

        self.hidden = int(self.cfg.hidden_size)
        self.vocab = int(self.cfg.vocab_size)
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.pattern = str(self.cfg.hybrid_override_pattern)
        self.eps = float(self.cfg.layer_norm_epsilon)
        self.max_seq_len = int(max_seq_len)

        # Mamba-2 geometry
        self.m_heads = int(self.cfg.mamba_num_heads)
        self.m_hd = int(self.cfg.mamba_head_dim)
        self.m_inter = self.m_heads * self.m_hd
        self.m_groups = int(self.cfg.n_groups)
        self.m_state = int(self.cfg.ssm_state_size)
        self.m_conv_dim = self.m_inter + 2 * self.m_groups * self.m_state
        self.m_proj_dim = self.m_inter + self.m_conv_dim + self.m_heads
        self.m_dt_min = float(self.cfg.time_step_limit[0])
        self.m_dt_max = float(self.cfg.time_step_limit[1])

        # Attention geometry (NoPE GQA)
        self.n_q = int(self.cfg.num_attention_heads)
        self.n_kv = int(self.cfg.num_key_value_heads)
        self.a_hd = int(getattr(self.cfg, "head_dim", self.hidden // self.n_q))
        self.q_dim = self.n_q * self.a_hd
        self.kv_dim = self.n_kv * self.a_hd
        self.attn_scale = 1.0 / (self.a_hd ** 0.5)

        # MoE geometry
        self.top_k = int(self.cfg.num_experts_per_tok)
        self.moe_inter = int(self.cfg.moe_intermediate_size)
        self.sh_inter = int(self.cfg.moe_shared_expert_intermediate_size)
        self.n_experts = int(self.cfg.n_routed_experts)
        self.n_group_r = int(self.cfg.n_group)
        self.topk_group = int(self.cfg.topk_group)
        self.routed_scale = float(self.cfg.routed_scaling_factor)
        self.norm_topk_prob = bool(self.cfg.norm_topk_prob)

        # Prepare per-layer descriptors & static states
        self.layer_specs: list[dict] = []
        self.conv_states: dict[int, torch.Tensor] = {}
        self.ssm_states: dict[int, torch.Tensor] = {}
        self.k_caches: dict[int, torch.Tensor] = {}
        self.v_caches: dict[int, torch.Tensor] = {}

        for i in range(self.n_layers):
            lt = self.pattern[i]
            layer = model.backbone.layers[i]
            spec: dict[str, Any] = {
                "idx": i,
                "type": lt,
                "norm_w": layer.norm.weight.to(device=self.dev, dtype=torch.bfloat16).contiguous(),
            }
            if lt == "M":
                mx = layer.mixer
                self.conv_states[i] = torch.zeros((self.m_conv_dim, 4), device=self.dev, dtype=torch.bfloat16)
                self.ssm_states[i] = torch.zeros((self.m_heads, self.m_hd, self.m_state), device=self.dev, dtype=torch.float32)
                spec.update({
                    "in_proj": mx.in_proj,
                    "out_proj": mx.out_proj,
                    "in_is_h4": isinstance(mx.in_proj, WarpBitH4Linear),
                    "out_is_h4": isinstance(mx.out_proj, WarpBitH4Linear),
                    "conv_w": mx.conv1d.weight.squeeze(1).to(device=self.dev, dtype=torch.bfloat16).contiguous(),
                    "conv_b": mx.conv1d.bias.to(device=self.dev, dtype=torch.bfloat16).contiguous() if mx.conv1d.bias is not None else None,
                    "A_log": mx.A_log.to(device=self.dev, dtype=torch.float32).contiguous(),
                    "D": mx.D.to(device=self.dev, dtype=torch.float32).contiguous(),
                    "dt_bias": mx.dt_bias.to(device=self.dev, dtype=torch.float32).contiguous(),
                    "m_norm_w": mx.norm.weight.to(device=self.dev, dtype=torch.bfloat16).contiguous(),
                })
            elif lt == "*":
                mx = layer.mixer
                self.k_caches[i] = torch.zeros((self.n_kv, self.max_seq_len, self.a_hd), device=self.dev, dtype=torch.bfloat16)
                self.v_caches[i] = torch.zeros((self.n_kv, self.max_seq_len, self.a_hd), device=self.dev, dtype=torch.bfloat16)
                spec.update({
                    "q_proj": mx.q_proj, "k_proj": mx.k_proj, "v_proj": mx.v_proj, "o_proj": mx.o_proj,
                    "is_h4": isinstance(mx.q_proj, WarpBitH4Linear),
                })
            elif lt == "E":
                mx = layer.mixer
                rm = mx.routed_moe
                sh = mx.shared_experts
                spec.update({
                    "gate_w": mx.gate.weight.to(device=self.dev, dtype=torch.float32).contiguous(),
                    "gate_bias": mx.gate.e_score_correction_bias.to(device=self.dev, dtype=torch.float32).contiguous(),
                    "routed": rm,
                    "routed_is_h4": isinstance(rm, WarpBitH4MoE),
                    "sh_up": sh.up_proj,
                    "sh_dn": sh.down_proj,
                    "sh_is_h4": isinstance(sh.up_proj, WarpBitH4Linear),
                })
            self.layer_specs.append(spec)

        self.norm_f_w = model.backbone.norm_f.weight.to(device=self.dev, dtype=torch.bfloat16).contiguous()
        self.emb = model.backbone.embeddings
        self.lm_head = model.lm_head

        # Static B=1 scratch buffers (100% fixed addresses for CUDA Graph!)
        self.static_tok = torch.zeros((1,), device=self.dev, dtype=torch.int64)
        self.cur_pos = torch.zeros((1,), device=self.dev, dtype=torch.int64)
        self.tmp_f32 = torch.empty((8 * max(self.vocab, 16384),), device=self.dev, dtype=torch.float32)

        self.b_emb_f16 = torch.empty((1, self.hidden), device=self.dev, dtype=torch.float16)
        self.b_h = torch.empty((1, self.hidden), device=self.dev, dtype=torch.bfloat16)
        self.b_xn_bf16 = torch.empty((1, self.hidden), device=self.dev, dtype=torch.bfloat16)
        self.b_xn_fp16 = torch.empty((1, self.hidden), device=self.dev, dtype=torch.float16)
        self.b_xrot_bf16 = torch.empty((1, self.hidden), device=self.dev, dtype=torch.bfloat16)
        self.b_xpad_2816 = torch.zeros((1, 2816), device=self.dev, dtype=torch.float16)
        self.b_xrot_2816 = torch.empty((1, 2816), device=self.dev, dtype=torch.float16)

        self.b_m_proj = torch.empty((1, self.m_proj_dim), device=self.dev, dtype=torch.bfloat16)
        self.b_m_conv = torch.empty((self.m_conv_dim,), device=self.dev, dtype=torch.float32)
        self.b_m_yg = torch.empty((self.m_inter,), device=self.dev, dtype=torch.float32)
        self.b_m_scan = torch.empty((1, self.m_inter), device=self.dev, dtype=torch.bfloat16)
        self.b_m_rot = torch.empty((1, self.m_inter), device=self.dev, dtype=torch.bfloat16)

        self.b_q = torch.empty((1, self.q_dim), device=self.dev, dtype=torch.bfloat16)
        self.b_k = torch.empty((1, self.kv_dim), device=self.dev, dtype=torch.bfloat16)
        self.b_v = torch.empty((1, self.kv_dim), device=self.dev, dtype=torch.bfloat16)
        self.b_attn = torch.empty((1, self.q_dim), device=self.dev, dtype=torch.bfloat16)
        self.b_arot = torch.empty((1, self.q_dim), device=self.dev, dtype=torch.bfloat16)

        self.b_delta_bf16 = torch.empty((1, self.hidden), device=self.dev, dtype=torch.bfloat16)
        self.b_y_up = torch.empty((self.top_k, self.moe_inter), device=self.dev, dtype=torch.float16)
        self.b_act_pad = torch.empty((self.top_k, 2048), device=self.dev, dtype=torch.float16)
        self.b_act_rot = torch.empty((self.top_k, 2048), device=self.dev, dtype=torch.float16)
        self.b_y_dn = torch.empty((self.top_k, self.hidden), device=self.dev, dtype=torch.float16)

        self.b_sh_up = torch.empty((1, self.sh_inter), device=self.dev, dtype=torch.bfloat16)
        self.b_sh_rot = torch.empty((1, self.sh_inter), device=self.dev, dtype=torch.bfloat16)
        self.b_sh_dn = torch.empty((1, self.hidden), device=self.dev, dtype=torch.bfloat16)
        self.b_r_scores = torch.empty((self.n_experts,), device=self.dev, dtype=torch.float32)
        self.b_r_choice = torch.empty((self.n_experts,), device=self.dev, dtype=torch.float32)
        self.b_top_idx = torch.empty((self.top_k,), device=self.dev, dtype=torch.int64)
        self.b_top_w = torch.empty((self.top_k,), device=self.dev, dtype=torch.float32)
        self.static_logits = torch.empty((1, self.vocab), device=self.dev, dtype=torch.float16)

        # Warmup & capture full 52-layer CUDA Graph
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(3):
                self._graph_body()
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(self.graph):
                self._graph_body()
        torch.cuda.synchronize()

    def _rot_bf16(self, src_p: int, dst_p: int, m: int, k: int, masks, st: int):
        if masks is not None:
            self.lh4.launch_h4_randh128_keyed_bf16(src_p, dst_p, m, k, masks[0], masks[1], masks[2], masks[3], st)
        else:
            self.lh4.launch_h4_randh128_bf16(src_p, dst_p, m, k, st)

    def _rot_fp16(self, src_p: int, dst_p: int, m: int, k: int, masks, st: int):
        if masks is not None:
            self.lh4.launch_h4_randh128_keyed_fp16(src_p, dst_p, m, k, masks[0], masks[1], masks[2], masks[3], st)
        else:
            self.lh4.launch_h4_randh128_fp16(src_p, dst_p, m, k, st)

    def _graph_body(self):
        st = torch.cuda.current_stream().cuda_stream
        lh4, ld, ln = self.lh4, self.ld, self.ln
        tmp_p = self.tmp_f32.data_ptr()

        # 0. Zero-Copy Cone-Decentered Q4 embed -> BF16 residual stream
        if self.emb.cone_mu is not None:
            lh4.launch_h4_embed_decentered_fp16(
                self.emb.qr_dev, self.emb.s_dev, self.emb.cone_mu.data_ptr(),
                self.static_tok.data_ptr(), self.b_emb_f16.data_ptr(), 1, self.hidden, self.vocab, st,
            )
        else:
            lh4.launch_h4_embed_fp16(
                self.emb.qr_dev, self.emb.s_dev,
                self.static_tok.data_ptr(), self.b_emb_f16.data_ptr(), 1, self.hidden, self.vocab, st,
            )
        self.b_h.copy_(self.b_emb_f16)

        for sp in self.layer_specs:
            i = sp["idx"]
            lt = sp["type"]
            if lt == "M":
                ln.launch_rmsnorm_bf16_dual(
                    self.b_h.data_ptr(), sp["norm_w"].data_ptr(),
                    self.b_xn_bf16.data_ptr(), 0, self.hidden, self.eps, st,
                )
                if sp["in_is_h4"]:
                    lin = sp["in_proj"]
                    self._rot_bf16(self.b_xn_bf16.data_ptr(), self.b_xrot_bf16.data_ptr(), 1, self.hidden, lin.rot_masks, st)
                    lh4.launch_h4_project_bf16(
                        lin.qt.data_ptr(), lin.scales.data_ptr(), self.b_xrot_bf16.data_ptr(),
                        self.b_m_proj.data_ptr(), tmp_p, self.m_proj_dim, self.hidden, 1, 1, 8, 2, st,
                    )
                else:
                    lh4.launch_bf16_gemv_b1(
                        sp["in_proj"].weight.data_ptr(), self.b_xn_bf16.data_ptr(), 0,
                        self.b_m_proj.data_ptr(), self.m_proj_dim, self.hidden, st,
                    )

                cb_p = sp["conv_b"].data_ptr() if sp["conv_b"] is not None else 0
                ln.launch_mamba2_step_fused_bf16(
                    self.b_m_proj.data_ptr(), self.conv_states[i].data_ptr(),
                    sp["conv_w"].data_ptr(), cb_p, self.b_m_conv.data_ptr(),
                    self.ssm_states[i].data_ptr(), sp["A_log"].data_ptr(), sp["D"].data_ptr(),
                    sp["dt_bias"].data_ptr(), self.b_m_yg.data_ptr(),
                    sp["m_norm_w"].data_ptr(), self.b_m_scan.data_ptr(),
                    self.m_heads, self.m_hd, self.m_groups, self.m_state,
                    self.m_dt_min, self.m_dt_max, self.eps, st,
                )

                if sp["out_is_h4"]:
                    lin = sp["out_proj"]
                    self._rot_bf16(self.b_m_scan.data_ptr(), self.b_m_rot.data_ptr(), 1, self.m_inter, lin.rot_masks, st)
                    lh4.launch_h4_project_bf16(
                        lin.qt.data_ptr(), lin.scales.data_ptr(), self.b_m_rot.data_ptr(),
                        self.b_delta_bf16.data_ptr(), tmp_p, self.hidden, self.m_inter, 1, 2, 4, 1, st,
                    )
                else:
                    lh4.launch_bf16_gemv_b1(
                        sp["out_proj"].weight.data_ptr(), self.b_m_scan.data_ptr(), 0,
                        self.b_delta_bf16.data_ptr(), self.hidden, self.m_inter, st,
                    )
                ln.launch_add_residual_bf16(self.b_h.data_ptr(), self.b_delta_bf16.data_ptr(), self.hidden, 0, st)

            elif lt == "*":
                ln.launch_rmsnorm_bf16_dual(
                    self.b_h.data_ptr(), sp["norm_w"].data_ptr(),
                    self.b_xn_bf16.data_ptr(), 0, self.hidden, self.eps, st,
                )
                if sp["is_h4"]:
                    q_lin, k_lin, v_lin = sp["q_proj"], sp["k_proj"], sp["v_proj"]
                    same_rot = (q_lin.rot_masks == k_lin.rot_masks == v_lin.rot_masks)
                    if same_rot:
                        self._rot_bf16(self.b_xn_bf16.data_ptr(), self.b_xrot_bf16.data_ptr(), 1, self.hidden, q_lin.rot_masks, st)
                    for lin, dst, out_d in ((q_lin, self.b_q, self.q_dim), (k_lin, self.b_k, self.kv_dim), (v_lin, self.b_v, self.kv_dim)):
                        if not same_rot:
                            self._rot_bf16(self.b_xn_bf16.data_ptr(), self.b_xrot_bf16.data_ptr(), 1, self.hidden, lin.rot_masks, st)
                        lh4.launch_h4_project_bf16(
                            lin.qt.data_ptr(), lin.scales.data_ptr(), self.b_xrot_bf16.data_ptr(),
                            dst.data_ptr(), tmp_p, out_d, self.hidden, 1, 1, 4, 1, st,
                        )
                else:
                    lh4.launch_bf16_gemv_b1(sp["q_proj"].weight.data_ptr(), self.b_xn_bf16.data_ptr(), 0, self.b_q.data_ptr(), self.q_dim, self.hidden, st)
                    lh4.launch_bf16_gemv_b1(sp["k_proj"].weight.data_ptr(), self.b_xn_bf16.data_ptr(), 0, self.b_k.data_ptr(), self.kv_dim, self.hidden, st)
                    lh4.launch_bf16_gemv_b1(sp["v_proj"].weight.data_ptr(), self.b_xn_bf16.data_ptr(), 0, self.b_v.data_ptr(), self.kv_dim, self.hidden, st)

                ln.launch_gqa_nope_decode_b1_bf16(
                    self.b_q.data_ptr(), self.b_k.data_ptr(), self.b_v.data_ptr(),
                    self.k_caches[i].data_ptr(), self.v_caches[i].data_ptr(),
                    self.cur_pos.data_ptr(), self.b_attn.data_ptr(),
                    self.n_q, self.n_kv, self.max_seq_len, self.a_hd, self.attn_scale, st,
                )
                if sp["is_h4"]:
                    lin = sp["o_proj"]
                    self._rot_bf16(self.b_attn.data_ptr(), self.b_arot.data_ptr(), 1, self.q_dim, lin.rot_masks, st)
                    lh4.launch_h4_project_bf16(
                        lin.qt.data_ptr(), lin.scales.data_ptr(), self.b_arot.data_ptr(),
                        self.b_delta_bf16.data_ptr(), tmp_p, self.hidden, self.q_dim, 1, 2, 4, 1, st,
                    )
                else:
                    lh4.launch_bf16_gemv_b1(sp["o_proj"].weight.data_ptr(), self.b_attn.data_ptr(), 0, self.b_delta_bf16.data_ptr(), self.hidden, self.q_dim, st)
                ln.launch_add_residual_bf16(self.b_h.data_ptr(), self.b_delta_bf16.data_ptr(), self.hidden, 0, st)

            elif lt == "E":
                ln.launch_rmsnorm_bf16_dual(
                    self.b_h.data_ptr(), sp["norm_w"].data_ptr(),
                    self.b_xn_bf16.data_ptr(), self.b_xn_fp16.data_ptr(), self.hidden, self.eps, st,
                )
                # 1. Fused NemotronHTopkRouter (~8 us/layer vs 290 us in PyTorch!)
                if self.n_group_r == 1:
                    ln.launch_nemotron_router_topk_bf16(
                        self.b_xn_bf16.data_ptr(), sp["gate_w"].data_ptr(), sp["gate_bias"].data_ptr(),
                        self.b_r_scores.data_ptr(), self.b_r_choice.data_ptr(),
                        self.b_top_idx.data_ptr(), self.b_top_w.data_ptr(),
                        self.n_experts, self.hidden, self.top_k, int(self.norm_topk_prob), self.routed_scale, st,
                    )
                    top_idx, top_w = self.b_top_idx, self.b_top_w
                else:
                    r_scores = F.linear(self.b_xn_bf16.float(), sp["gate_w"]).sigmoid()
                    s_choice = r_scores + sp["gate_bias"].unsqueeze(0)
                    g_sc = s_choice.view(1, self.n_group_r, self.n_experts // self.n_group_r).topk(2, dim=-1)[0].sum(dim=-1)
                    g_idx = torch.topk(g_sc, k=self.topk_group, dim=-1, sorted=False)[1]
                    g_mask = torch.zeros_like(g_sc).scatter_(1, g_idx, 1.0)
                    s_mask = g_mask.unsqueeze(-1).expand(1, self.n_group_r, self.n_experts // self.n_group_r).reshape(1, self.n_experts)
                    s_choice = s_choice.masked_fill(~s_mask.bool(), 0.0)
                    top_idx = torch.topk(s_choice, k=self.top_k, dim=-1, sorted=False)[1][0]
                    top_w = r_scores[0].gather(0, top_idx)
                    if self.norm_topk_prob:
                        top_w = top_w / (top_w.sum() + 1e-20)
                    top_w = (top_w * self.routed_scale).contiguous()

                # 2. Routed MoE (single fused GPU kernel for ALL top-6 experts!)
                rm = sp["routed"]
                if sp["routed_is_h4"]:
                    self._rot_fp16(self.b_xn_fp16.data_ptr(), self.b_xrot_2816.data_ptr(), 1, rm.up_k_pad, rm.up_rot_masks, st)
                    ln.launch_h4_moe_b1_fp16(
                        rm.up_qt.data_ptr(), rm.up_s.data_ptr(), self.b_xrot_2816.data_ptr(),
                        top_idx.data_ptr(), self.b_y_up.data_ptr(),
                        self.moe_inter, rm.up_k_pad, self.top_k, 0, st,
                    )
                    ln.launch_relu2_pad_fp16(self.b_y_up.data_ptr(), self.b_act_pad.data_ptr(), self.top_k, self.moe_inter, rm.dn_k_pad, st)
                    self._rot_fp16(self.b_act_pad.data_ptr(), self.b_act_rot.data_ptr(), self.top_k, rm.dn_k_pad, rm.dn_rot_masks, st)
                    ln.launch_h4_moe_b1_fp16(
                        rm.dn_qt.data_ptr(), rm.dn_s.data_ptr(), self.b_act_rot.data_ptr(),
                        top_idx.data_ptr(), self.b_y_dn.data_ptr(),
                        self.hidden, rm.dn_k_pad, self.top_k, 1, st,
                    )
                else:
                    self.b_xpad_2816[:, : self.hidden].copy_(self.b_xn_fp16)
                    self._rot_fp16(self.b_xpad_2816.data_ptr(), self.b_xrot_2816.data_ptr(), 1, rm.up_k_pad, rm.up_rot_masks, st)
                    if rm.is_2b:
                        ld.launch_f2_256s_2b_moe_b1(
                            rm.up_q4.data_ptr(), rm.up_s.data_ptr(),
                            self.b_xrot_2816.data_ptr(), top_idx.data_ptr(), self.b_y_up.data_ptr(),
                            self.moe_inter, rm.up_k_pad, self.top_k, 0, 75, st,
                        )
                    else:
                        ld.launch_f2_256s_2p5_moe_b1(
                            rm.up_q4.data_ptr(), rm.up_q1.data_ptr(), rm.up_s.data_ptr(),
                            self.b_xrot_2816.data_ptr(), top_idx.data_ptr(), self.b_y_up.data_ptr(),
                            self.moe_inter, rm.up_k_pad, self.top_k, 0, 75, st,
                        )
                    ln.launch_relu2_pad_fp16(self.b_y_up.data_ptr(), self.b_act_pad.data_ptr(), self.top_k, self.moe_inter, rm.dn_k_pad, st)
                    self._rot_fp16(self.b_act_pad.data_ptr(), self.b_act_rot.data_ptr(), self.top_k, rm.dn_k_pad, rm.dn_rot_masks, st)
                    if rm.is_2b:
                        ld.launch_f2_256s_2b_moe_b1(
                            rm.dn_q4.data_ptr(), rm.dn_s.data_ptr(),
                            self.b_act_rot.data_ptr(), top_idx.data_ptr(), self.b_y_dn.data_ptr(),
                            self.hidden, rm.dn_k_pad, self.top_k, 1, 75, st,
                        )
                    else:
                        ld.launch_f2_256s_2p5_moe_b1(
                            rm.dn_q4.data_ptr(), rm.dn_q1.data_ptr(), rm.dn_s.data_ptr(),
                            self.b_act_rot.data_ptr(), top_idx.data_ptr(), self.b_y_dn.data_ptr(),
                            self.hidden, rm.dn_k_pad, self.top_k, 1, 75, st,
                        )

                # 3. Shared expert (H4 on 12G, fast BF16 GEMV on 24G) + fused ReLU^2!
                if sp["sh_is_h4"]:
                    su, sd = sp["sh_up"], sp["sh_dn"]
                    self._rot_bf16(self.b_xn_bf16.data_ptr(), self.b_xrot_bf16.data_ptr(), 1, self.hidden, su.rot_masks, st)
                    lh4.launch_h4_project_bf16(
                        su.qt.data_ptr(), su.scales.data_ptr(), self.b_xrot_bf16.data_ptr(),
                        self.b_sh_up.data_ptr(), tmp_p, self.sh_inter, self.hidden, 1, 2, 4, 1, st,
                    )
                    ln.launch_relu2_bf16_inplace(self.b_sh_up.data_ptr(), self.sh_inter, st)
                    self._rot_bf16(self.b_sh_up.data_ptr(), self.b_sh_rot.data_ptr(), 1, self.sh_inter, sd.rot_masks, st)
                    lh4.launch_h4_project_bf16(
                        sd.qt.data_ptr(), sd.scales.data_ptr(), self.b_sh_rot.data_ptr(),
                        self.b_sh_dn.data_ptr(), tmp_p, self.hidden, self.sh_inter, 1, 2, 4, 1, st,
                    )
                else:
                    lh4.launch_bf16_gemv_b1(sp["sh_up"].weight.data_ptr(), self.b_xn_bf16.data_ptr(), 0, self.b_sh_up.data_ptr(), self.sh_inter, self.hidden, st)
                    ln.launch_relu2_bf16_inplace(self.b_sh_up.data_ptr(), self.sh_inter, st)
                    lh4.launch_bf16_gemv_b1(sp["sh_dn"].weight.data_ptr(), self.b_sh_up.data_ptr(), 0, self.b_sh_dn.data_ptr(), self.hidden, self.sh_inter, st)

                # 4. Fused weighted reduce + shared add + residual update
                ln.launch_moe_weighted_add_shared_bf16(
                    self.b_h.data_ptr(), self.b_y_dn.data_ptr(), top_w.data_ptr(),
                    self.b_sh_dn.data_ptr(), self.top_k, self.hidden, 0, st,
                )

        # Final RMSNorm + H4 lm_head
        ln.launch_rmsnorm_bf16_dual(
            self.b_h.data_ptr(), self.norm_f_w.data_ptr(),
            0, self.b_xn_fp16.data_ptr(), self.hidden, self.eps, st,
        )
        self._rot_fp16(self.b_xn_fp16.data_ptr(), self.b_xrot_2816.data_ptr(), 1, self.hidden, self.lm_head.rot_masks, st)
        lh4.launch_h4_project_fp16(
            self.lm_head.qt.data_ptr(), self.lm_head.scales.data_ptr(), self.b_xrot_2816.data_ptr(),
            self.static_logits.data_ptr(), tmp_p, self.vocab, self.hidden, 1, 1, 8, 2, st,
        )

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, eos_token_id: int | None, max_new_tokens: int = 256) -> tuple[list[int], dict]:
        mod = sys.modules[self.model.__class__.__module__]
        cache_cls = mod.HybridMambaAttentionDynamicCache
        ids = input_ids.to(device=self.dev, dtype=torch.int64)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        prompt_len = int(ids.size(1))
        if prompt_len + max_new_tokens > self.max_seq_len:
            max_new_tokens = max(1, self.max_seq_len - prompt_len)

        # 1. Exact Prefill into HybridMambaAttentionDynamicCache
        cache = cache_cls(self.cfg, batch_size=1, dtype=torch.bfloat16, device=self.dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model(input_ids=ids, cache_params=cache, use_cache=True)
        nxt = int(torch.argmax(out.logits[0, -1, :]).item())

        # 2. Handoff Mamba-2 & Attention states into static CUDA-Graph buffers
        for i in range(self.n_layers):
            lt = self.pattern[i]
            if lt == "M":
                self.conv_states[i].copy_(cache.conv_states[i][0])
                self.ssm_states[i].copy_(cache.ssm_states[i][0])
            elif lt == "*":
                self.k_caches[i][:, :prompt_len, :].copy_(cache.key_cache[i][0])
                self.v_caches[i][:, :prompt_len, :].copy_(cache.value_cache[i][0])
        torch.cuda.synchronize()
        ttft = time.perf_counter() - t0

        gen = [nxt]
        if eos_token_id is not None and nxt == eos_token_id:
            return gen, {"ttft_s": round(ttft, 3), "decode_tok_s": 0.0, "tokens": 1}

        # 3. Full-Model CUDA-Graph B=1 Decode Loop (1 CPU replay per token!)
        td0 = time.perf_counter()
        for step in range(max_new_tokens - 1):
            self.static_tok.fill_(nxt)
            self.cur_pos.fill_(prompt_len + step)
            self.graph.replay()
            nxt = int(torch.argmax(self.static_logits[0]).item())
            gen.append(nxt)
            if eos_token_id is not None and nxt == eos_token_id:
                break
        torch.cuda.synchronize()
        td = time.perf_counter() - td0
        tok_s = max(len(gen) - 1, 1) / max(td, 1e-6)
        return gen, {
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen),
            "ttft_s": round(ttft, 3),
            "decode_s": round(td, 3),
            "decode_tok_s": round(tok_s, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(self.dev) / (1024 ** 3), 3),
        }

