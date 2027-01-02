# SPDX-License-Identifier: Apache-2.0
"""Thin Apache-2.0 LLM inference loader backed by the prebuilt WarpBit v1.1+ native C-ABI.

All compressed tensor parsing, multi-band decoding, routed MoE dispatch, tiered
memory-mapped table lookups, causal-conv1d, and Gated DeltaNet (GDN) recurrence
execute inside the prebuilt closed-source native library (`.dll` / `.so`).
Requires zero external C++/CUDA compilation and zero `fla`/`causal-conv1d` wheels.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import hashlib
import io
import json
import math
import mmap
import re
import struct
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .loader import ConsumerRuntime, WbDtype

_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

_TRIPWIRE_INSTALLED = False


def _demand(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def install_zero_fallback_tripwire() -> None:
    """Abort immediately if any framework warning signals a silent degraded path."""
    global _TRIPWIRE_INSTALLED
    if _TRIPWIRE_INSTALLED:
        return
    orig_showwarning = warnings.showwarning

    def _tripwire(message, category, filename, lineno, file=None, line=None):
        text = str(message).lower()
        if "falling back" in text or "slow path" in text:
            raise RuntimeError(f"[WarpBit Zero-Fallback Tripwire] {message}")
        orig_showwarning(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = _tripwire
    _TRIPWIRE_INSTALLED = True


def _active_wb_dtype(rt: ConsumerRuntime, device: torch.device) -> Tuple[WbDtype, torch.dtype]:
    info = rt.device_info()
    if info.has_bf16 and torch.cuda.is_bf16_supported():
        return WbDtype.BF16, torch.bfloat16
    return WbDtype.FP16, torch.float16


def _sync_rt_stream(rt: ConsumerRuntime, device: torch.device) -> None:
    if device.type == "cuda":
        rt.set_stream(int(torch.cuda.current_stream(device).cuda_stream))


def _derive_randsign_f32(prefix: str, name: str, ncols: int) -> np.ndarray:
    digest = hashlib.sha256(f"{prefix}{name}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vec = (torch.randint(0, 2, (int(ncols),), generator=gen, dtype=torch.int8) * 2) - 1
    return np.ascontiguousarray(vec.to(torch.float32).numpy(), dtype=np.float32)


def _parse_gguf_v3(
    mm: mmap.mmap, file_size: int
) -> Tuple[Dict[str, Any], int, Dict[str, Tuple[Tuple[int, ...], int, int, int]]]:
    """Parse standard GGUF v3 header into KV metadata and tensor byte spans."""
    magic = mm[0:4]
    _demand(magic == b"GGUF", f"Invalid GGUF magic: {magic!r}")
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
    _demand(ver >= 2, f"Unsupported GGUF version: {ver}")
    pos = 24

    def read_str() -> str:
        nonlocal pos
        (ln,) = struct.unpack_from("<Q", mm, pos)
        pos += 8
        s = mm[pos : pos + ln].decode("utf-8", errors="replace")
        pos += int(ln)
        return s

    def read_val(vt: int) -> Any:
        nonlocal pos
        if vt == 8:
            return read_str()
        if vt == 9:
            et, cnt = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            if cnt <= 64 and et in _GGUF_SCALAR_SIZES:
                return [read_val(et) for _ in range(int(cnt))]
            if et in _GGUF_SCALAR_SIZES:
                pos += int(cnt) * _GGUF_SCALAR_SIZES[et]
                return f"<array:{cnt}>"
            for _ in range(int(cnt)):
                read_val(et)
            return f"<array:{cnt}>"
        fmt_map = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }
        _demand(vt in fmt_map, f"Unsupported GGUF value type: {vt}")
        (val,) = struct.unpack_from(fmt_map[vt], mm, pos)
        pos += _GGUF_SCALAR_SIZES[vt]
        return val

    kv: Dict[str, Any] = {}
    for _ in range(int(n_kv)):
        k = read_str()
        (vt,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        kv[k] = read_val(int(vt))

    raw_list: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(int(n_tensors)):
        name = read_str()
        (nd,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        dims = tuple(int(d) for d in struct.unpack_from(f"<{nd}Q", mm, pos))
        pos += 8 * int(nd)
        tid, rel_off = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        raw_list.append((name, dims[::-1], int(tid), int(rel_off)))

    align = int(kv.get("general.alignment", 32))
    data_base = ((pos + align - 1) // align) * align

    raw_list.sort(key=lambda item: item[3])
    tbl: Dict[str, Tuple[Tuple[int, ...], int, int, int]] = {}
    for idx, (name, shp, tid, rel_off) in enumerate(raw_list):
        next_off = raw_list[idx + 1][3] if idx + 1 < len(raw_list) else (file_size - data_base)
        tbl[name] = (shp, tid, rel_off, int(next_off - rel_off))
    return kv, data_base, tbl


def _read_dense_tensor(raw: memoryview, shape: Tuple[int, ...], tid: int) -> torch.Tensor:
    if tid == 0:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(shape)
    if tid == 1:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).view(shape)
    if tid == 30:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).view(torch.bfloat16).view(shape)
    if tid == 26:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.int32).copy()).view(shape)
    if tid == 27:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.int64).copy()).view(shape)
    raise RuntimeError(f"Unsupported dense GGUF tensor type id={tid}")


def _set_nested_attr(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], mod)


def _get_nested_attr(root: nn.Module, dotted: str) -> Any:
    cur = root
    for p in dotted.split("."):
        cur = getattr(cur, p)
    return cur


def _assign_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    leaf = parts[-1]
    if leaf in cur._parameters:
        cur._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    else:
        cur.register_buffer(leaf, tensor, persistent=True)


class OpaqueWeightLinear(nn.Module):
    """Thin PyTorch module delegating compressed linear inference to the native C-ABI."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        handle: int,
        runtime: ConsumerRuntime,
        wb_dtype: WbDtype,
        act_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
        orig_in_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.orig_in_features = int(orig_in_features) if orig_in_features is not None else int(in_features)
        self.out_features = int(out_features)
        self._handle = int(handle)
        self._rt = runtime
        self._wb_dtype = wb_dtype
        self._act_dtype = act_dtype
        if bias is not None:
            self.register_buffer("_bias", bias.to(dtype=act_dtype).contiguous(), persistent=False)
        else:
            self._bias = None

    def close(self) -> None:
        if self._handle:
            self._rt.weight_destroy(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, int(orig_shape[-1]))
        if x2d.shape[-1] < self.in_features:
            pad_cols = self.in_features - int(x2d.shape[-1])
            x2d = F.pad(x2d, (0, pad_cols), value=0.0)
        elif x2d.shape[-1] > self.in_features:
            x2d = x2d[:, : self.in_features]
        if x2d.dtype != self._act_dtype or not x2d.is_contiguous():
            x2d = x2d.to(dtype=self._act_dtype).contiguous()
        m = int(x2d.shape[0])
        y = torch.empty((m, self.out_features), device=x2d.device, dtype=self._act_dtype)
        _sync_rt_stream(self._rt, x2d.device)
        b_ptr = int(self._bias.data_ptr()) if self._bias is not None else 0
        self._rt.weight_linear_ptrs(
            self._wb_dtype,
            self._handle,
            int(x2d.data_ptr()),
            b_ptr,
            int(y.data_ptr()),
            m,
        )
        return y.view(*orig_shape[:-1], self.out_features)


class OpaqueMoEExperts(nn.Module):
    """Thin PyTorch MoE experts module backed by native GPU C-ABI dispatch."""

    def __init__(
        self,
        num_experts: int,
        d_ff: int,
        d_in: int,
        handle: int,
        runtime: ConsumerRuntime,
        wb_dtype: WbDtype,
        act_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.d_ff = int(d_ff)
        self.d_in = int(d_in)
        self._handle = int(handle)
        self._rt = runtime
        self._wb_dtype = wb_dtype
        self._act_dtype = act_dtype
        self._experts_implementation = "warpbit_native_grouped_mm"

    def close(self) -> None:
        if self._handle:
            self._rt.moe_destroy(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @torch.inference_mode()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        x2d = hidden_states.reshape(-1, self.d_in)
        if x2d.dtype != self._act_dtype or not x2d.is_contiguous():
            x2d = x2d.to(dtype=self._act_dtype).contiguous()
        tki = top_k_index.to(device=x2d.device, dtype=torch.int32).contiguous()
        tkw = top_k_weights.to(device=x2d.device, dtype=torch.float32).contiguous()
        t_tok = int(x2d.shape[0])
        k_top = int(tki.shape[-1])
        out = torch.empty((t_tok, self.d_in), device=x2d.device, dtype=self._act_dtype)
        _sync_rt_stream(self._rt, x2d.device)
        self._rt.moe_forward_ptrs(
            self._wb_dtype,
            self._handle,
            t_tok,
            k_top,
            int(x2d.data_ptr()),
            int(tki.data_ptr()),
            int(tkw.data_ptr()),
            int(out.data_ptr()),
        )
        return out


class OpaqueMmapTable(nn.Module):
    """Thin zero-copy mmap embedding table backed by native C-ABI row lookup."""

    def __init__(
        self,
        handle: int,
        runtime: ConsumerRuntime,
        act_dtype: torch.dtype,
        mm_ref: mmap.mmap,
        fh_ref: Any,
    ) -> None:
        super().__init__()
        self._handle = int(handle)
        self._rt = runtime
        self._act_dtype = act_dtype
        self._mm_ref = mm_ref
        self._fh_ref = fh_ref
        self.register_buffer("weight", torch.empty(0, dtype=act_dtype, device="cpu"), persistent=False)

    def close(self) -> None:
        if self._handle:
            self._rt.table_destroy(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        ids_np = np.ascontiguousarray(
            input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy(),
            dtype=np.int64,
        )
        out_np = np.empty((ids_np.shape[0], 128), dtype=np.float32)
        self._rt.table_lookup_f32_ptrs(
            self._handle,
            int(ids_np.ctypes.data),
            int(ids_np.shape[0]),
            int(out_np.ctypes.data),
        )
        return torch.from_numpy(out_np).to(device=input_ids.device, dtype=self._act_dtype).view(*orig_shape, 128)


def verify_native_gdn_kernels_active(
    rt: ConsumerRuntime, wb_dtype: WbDtype, act_dtype: torch.dtype
) -> Dict[str, str]:
    """Bind WarpBit's native GPU causal_conv1d_fn, causal_conv1d_update & GDN C-ABI into Transformers."""
    rt.require_llm_ext()
    _demand(hasattr(rt._lib, "wb_c_causal_conv1d_fn"), "Missing native causal_conv1d_fn export in binary.")
    _demand(hasattr(rt._lib, "wb_c_causal_conv1d_update"), "Missing native causal_conv1d_update export in binary.")
    _demand(hasattr(rt._lib, "wb_c_gdn_forward"), "Missing native GDN export in binary.")
    install_zero_fallback_tripwire()

    def _wb_conv1d_fn(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        activation: Optional[str] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        xc = x.to(dtype=act_dtype).contiguous()
        wc = weight.to(device=xc.device, dtype=act_dtype).contiguous()
        bc = bias.to(device=xc.device, dtype=act_dtype).contiguous() if bias is not None else None
        out = torch.empty_like(xc)
        _sync_rt_stream(rt, xc.device)
        apply_silu = str(activation or "").lower() in ("silu", "swish")
        rt.causal_conv1d_fn_ptrs(
            wb_dtype,
            int(xc.data_ptr()),
            int(wc.data_ptr()),
            int(bc.data_ptr()) if bc is not None else 0,
            int(out.data_ptr()),
            int(xc.shape[0]),
            int(xc.shape[1]),
            int(xc.shape[2]),
            int(wc.shape[-1]),
            apply_silu,
        )
        return out.to(dtype=x.dtype)

    def _wb_conv1d_update(
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        activation: Optional[str] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        was_2d = x.ndim == 2
        x3 = x.unsqueeze(-1) if was_2d else x
        xc = x3.to(dtype=act_dtype).contiguous()
        st = conv_state.to(dtype=act_dtype)
        st_c = st if st.is_contiguous() else st.contiguous()
        wc = weight.to(device=xc.device, dtype=act_dtype).contiguous()
        bc = bias.to(device=xc.device, dtype=act_dtype).contiguous() if bias is not None else None
        out = torch.empty_like(xc)
        _sync_rt_stream(rt, xc.device)
        apply_silu = str(activation or "").lower() in ("silu", "swish")
        rt.causal_conv1d_update_ptrs(
            wb_dtype,
            int(xc.data_ptr()),
            int(st_c.data_ptr()),
            int(wc.data_ptr()),
            int(bc.data_ptr()) if bc is not None else 0,
            int(out.data_ptr()),
            int(xc.shape[0]),
            int(xc.shape[1]),
            int(xc.shape[2]),
            int(wc.shape[-1]),
            apply_silu,
        )
        if st_c.data_ptr() != conv_state.data_ptr():
            conv_state.copy_(st_c.to(dtype=conv_state.dtype))
        res = out.to(dtype=x.dtype)
        return res.squeeze(-1) if was_2d else res

    def _wb_gdn_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        orig_dtype = query.dtype
        qc = query.to(dtype=act_dtype).contiguous()
        kc = key.to(dtype=act_dtype).contiguous()
        vc = value.to(dtype=act_dtype).contiguous()
        gc_f32 = g.to(device=qc.device, dtype=torch.float32).contiguous()
        bc = beta.to(device=qc.device, dtype=act_dtype).contiguous()
        bsz, seq_len, h_k, d_k = int(qc.shape[0]), int(qc.shape[1]), int(qc.shape[2]), int(qc.shape[3])
        h_v, d_v = int(vc.shape[2]), int(vc.shape[3])
        if initial_state is None:
            state_io = torch.zeros((bsz, h_v, d_k, d_v), device=qc.device, dtype=torch.float32)
        else:
            state_io = initial_state.to(device=qc.device, dtype=torch.float32).clone().contiguous()
        out = torch.empty_like(vc)
        _sync_rt_stream(rt, qc.device)
        rt.gdn_forward_ptrs(
            wb_dtype,
            int(qc.data_ptr()),
            int(kc.data_ptr()),
            int(vc.data_ptr()),
            int(gc_f32.data_ptr()),
            int(bc.data_ptr()),
            int(state_io.data_ptr()),
            int(out.data_ptr()),
            bsz,
            seq_len,
            h_k,
            h_v,
            d_k,
            d_v,
            bool(use_qk_l2norm_in_kernel),
        )
        return out.to(dtype=orig_dtype), (state_io if output_final_state else None)

    bound: Dict[str, str] = {}
    for mod_path in (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
    ):
        try:
            mod = __import__(mod_path, fromlist=["*"])
        except Exception:
            continue
        mod.causal_conv1d_fn = _wb_conv1d_fn
        mod.causal_conv1d_update = _wb_conv1d_update
        setattr(mod, "torch_recurrent_gated_delta_rule", _wb_gdn_rule)
        setattr(mod, "torch_chunk_gated_delta_rule", _wb_gdn_rule)
        bound[mod_path] = "warpbit_native_c_abi"
    _demand(bool(bound), "Neither Qwen3_5 nor Qwen4 modeling module found in installed transformers.")
    return bound


def _coerce_pil_images(images: Sequence[Any]) -> List[Any]:
    from PIL import Image

    out: List[Any] = []
    for item in images:
        if isinstance(item, Image.Image):
            out.append(item.convert("RGB"))
            continue
        if isinstance(item, Path):
            with Image.open(item) as im:
                out.append(im.convert("RGB"))
            continue
        if isinstance(item, str):
            if item.startswith("data:image/"):
                _, b64 = item.split(",", 1)
                with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                    out.append(im.convert("RGB"))
                continue
            p = Path(item).expanduser()
            _demand(p.is_file(), f"Image file not found: {p}")
            with Image.open(p) as im:
                out.append(im.convert("RGB"))
            continue
        raise TypeError(f"Unsupported image input type: {type(item).__name__}")
    return out


@dataclass
class LoadedWarpBitLLM:
    arch: str
    model: nn.Module
    tokenizer: Any
    runtime: ConsumerRuntime
    embed_weight: torch.Tensor
    lm_head_weight: torch.Tensor
    device: torch.device
    act_dtype: torch.dtype
    vocab_device: str
    head_device: str
    load_sec: float
    gpu_allocated_gib: float
    _opaque_mods: List[Any]
    vision_model: Optional[nn.Module] = None
    processor: Optional[Any] = None
    full_config: Optional[Any] = None
    mmproj_path: Optional[str] = None
    _mm: Optional[mmap.mmap] = None
    _fh: Any = None
    _mm_vis: Optional[mmap.mmap] = None
    _fh_vis: Any = None

    @property
    def has_vision(self) -> bool:
        return self.vision_model is not None and self.processor is not None

    def close(self) -> None:
        for mod in self._opaque_mods:
            if hasattr(mod, "close"):
                mod.close()
        self._opaque_mods.clear()
        for attr in ("_mm", "_fh", "_mm_vis", "_fh_vis"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self.runtime.close()

    @torch.inference_mode()
    def _embed_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_weight.device.type == "cpu":
            ids_cpu = input_ids.to("cpu", non_blocking=False)
            return F.embedding(ids_cpu, self.embed_weight).to(device=self.device, dtype=self.act_dtype)
        return F.embedding(input_ids.to(self.device), self.embed_weight)

    @torch.inference_mode()
    def _project_logits(self, last_hidden: torch.Tensor) -> torch.Tensor:
        h = last_hidden.reshape(-1, last_hidden.shape[-1]).to(dtype=self.act_dtype)
        if self.lm_head_weight.device.type == "cpu":
            # Stream BF16/FP16 vocab chunks across PCIe onto GPU (~160 MiB scratch) for fast 12 GB inference
            vocab_n = int(self.lm_head_weight.shape[0])
            logits = torch.empty((h.shape[0], vocab_n), device=self.device, dtype=torch.float32)
            chunk = 16384
            for v0 in range(0, vocab_n, chunk):
                v1 = min(vocab_n, v0 + chunk)
                w_gpu = self.lm_head_weight[v0:v1].to(device=self.device, dtype=self.act_dtype, non_blocking=True)
                logits[:, v0:v1] = F.linear(h, w_gpu).float()
            return logits
        return F.linear(h.to(dtype=self.lm_head_weight.dtype), self.lm_head_weight).float()

    def _compute_mrope_prefill(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        mm_token_type_ids: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.arch == "qwen35":
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model as _MMCls
        else:
            try:
                from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel as _MMCls
            except ImportError:
                from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpModel as _MMCls

        proxy = object.__new__(_MMCls)
        proxy.__dict__["config"] = self.full_config
        proxy.__dict__["visual"] = self.vision_model
        proxy.__dict__["rope_deltas"] = None
        pos_ids, rope_deltas = _MMCls.get_rope_index(
            proxy,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )
        return pos_ids.to(self.device), rope_deltas.to(self.device)

    @torch.inference_mode()
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stream_callback: Optional[Any] = None,
        images: Optional[Sequence[Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Run native autoregressive generation (text-only or multimodal VLM with mmproj)."""
        eos_ids = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_val = self.tokenizer.eos_token_id
            if isinstance(eos_val, (list, tuple)):
                eos_ids.update(int(x) for x in eos_val)
            else:
                eos_ids.add(int(eos_val))
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

        has_images = bool(images)
        rope_deltas: Optional[torch.Tensor] = None
        position_ids: Optional[torch.Tensor] = None
        attention_mask: Optional[torch.Tensor] = None

        torch.cuda.synchronize(self.device)
        t_prefill0 = time.perf_counter()

        if has_images:
            _demand(
                self.has_vision,
                "Images were provided, but no companion mmproj vision tower is loaded. "
                "Place `mmproj-*.gguf` alongside the model GGUF or pass `--mmproj <path>`.",
            )
            pil_images = _coerce_pil_images(images or [])
            proc_inp = self.processor(text=[prompt_text], images=pil_images, return_tensors="pt")
            input_ids = proc_inp["input_ids"].to(self.device)
            attention_mask = proc_inp.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            mm_token_type_ids = proc_inp.get("mm_token_type_ids")
            if mm_token_type_ids is not None:
                mm_token_type_ids = mm_token_type_ids.to(self.device)
            pixel_values = proc_inp["pixel_values"].to(device=self.device, dtype=self.act_dtype)
            image_grid_thw = proc_inp["image_grid_thw"].to(self.device)

            embeds = self._embed_ids(input_ids)
            vis_out = self.vision_model(pixel_values, grid_thw=image_grid_thw, return_dict=True)
            img_feats = (
                vis_out.pooler_output
                if hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None
                else vis_out[0]
            )
            img_feats = img_feats.to(device=self.device, dtype=embeds.dtype)
            img_tok_id = int(getattr(self.full_config, "image_token_id", 248056))
            img_mask = (input_ids == img_tok_id)
            n_img_tok = int(img_mask.sum().item())
            _demand(
                n_img_tok == int(img_feats.shape[0]),
                f"Image token mismatch: prompt has {n_img_tok} image placeholders, vision tower produced {img_feats.shape[0]} features.",
            )
            embeds = embeds.masked_scatter(img_mask.unsqueeze(-1).expand_as(embeds), img_feats)
            position_ids, rope_deltas = self._compute_mrope_prefill(
                input_ids, image_grid_thw, attention_mask, mm_token_type_ids
            )
        else:
            input_ids = self.tokenizer.encode(prompt_text, return_tensors="pt").to(self.device)
            embeds = self._embed_ids(input_ids)

        prompt_len = int(input_ids.shape[1])
        prefill_kwargs: Dict[str, Any] = {"inputs_embeds": embeds, "use_cache": True}
        if attention_mask is not None:
            prefill_kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            prefill_kwargs["position_ids"] = position_ids
        if self.arch == "qwen4exp":
            prefill_kwargs["ple_input_ids"] = input_ids

        out = self.model(**prefill_kwargs)
        past = out.past_key_values
        logits = self._project_logits(out.last_hidden_state[:, -1:, :])
        torch.cuda.synchronize(self.device)
        prefill_sec = time.perf_counter() - t_prefill0

        generated: List[int] = []
        t_dec0 = time.perf_counter()
        cur_seq_len = prompt_len
        for _ in range(max_new_tokens):
            if temperature <= 1e-5:
                next_id = int(torch.argmax(logits[0]).item())
            else:
                probs = torch.softmax(logits[0] / float(temperature), dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cdf = torch.cumsum(sorted_probs, dim=-1)
                mask = cdf - sorted_probs > float(top_p)
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum()
                pick = int(torch.multinomial(sorted_probs, 1).item())
                next_id = int(sorted_idx[pick].item())

            if next_id in eos_ids:
                break
            generated.append(next_id)
            if stream_callback is not None:
                stream_callback(self.tokenizer.decode([next_id], skip_special_tokens=True))

            step_ids = torch.tensor([[next_id]], device=self.device, dtype=torch.long)
            step_emb = self._embed_ids(step_ids)
            dec_kwargs: Dict[str, Any] = {
                "inputs_embeds": step_emb,
                "past_key_values": past,
                "use_cache": True,
            }
            if rope_deltas is not None:
                step_pos = torch.full((3, 1, 1), cur_seq_len, device=self.device, dtype=torch.long)
                dec_kwargs["position_ids"] = step_pos + rope_deltas.to(device=self.device, dtype=torch.long)
            if self.arch == "qwen4exp":
                dec_kwargs["ple_input_ids"] = step_ids
            out = self.model(**dec_kwargs)
            past = out.past_key_values
            logits = self._project_logits(out.last_hidden_state[:, -1:, :])
            cur_seq_len += 1

        torch.cuda.synchronize(self.device)
        decode_sec = max(1e-6, time.perf_counter() - t_dec0)
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        tel = self.runtime.telemetry()
        stats = {
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated),
            "prefill_sec": round(prefill_sec, 3),
            "prefill_tok_s": round(prompt_len / max(1e-6, prefill_sec), 1),
            "decode_sec": round(decode_sec, 3),
            "decode_tok_s": round(len(generated) / decode_sec, 2),
            "peak_vram_gib": round(
                (float(torch.cuda.get_device_properties(self.device).total_memory) - float(torch.cuda.mem_get_info(self.device)[0]))
                / (1024.0 ** 3),
                3,
            ),
            "vision_active": has_images,
            "native_launches": tel.native_launches,
            "fallback_launches": tel.fallback_launches,
            "hot_path_mallocs": tel.hot_path_mallocs,
        }
        return text, stats


def _upload_embedded_codebooks(
    rt: ConsumerRuntime,
    mm: mmap.mmap,
    data_base: int,
    tbl: Dict[str, Tuple[Tuple[int, ...], int, int, int]],
) -> None:
    cb60 = np.zeros(60, dtype=np.float32)
    cb_t20: Optional[np.ndarray] = None
    cb_t3b2: Optional[np.ndarray] = None
    rlut16: Optional[np.ndarray] = None

    for name, (shp, tid, rel_off, n_bytes) in tbl.items():
        if not name.startswith("warpbit."):
            continue
        mv = memoryview(mm)[data_base + rel_off : data_base + rel_off + n_bytes]
        try:
            low = name.lower()
            if "cb_h2" in low:
                cb60[0:4] = _read_dense_tensor(mv, shp, tid).float().reshape(4).numpy()
            elif "cb_h3" in low:
                cb60[4:12] = _read_dense_tensor(mv, shp, tid).float().reshape(8).numpy()
            elif "cb_h4" in low or low.endswith("_h4.weight"):
                cb60[12:28] = _read_dense_tensor(mv, shp, tid).float().reshape(16).numpy()
            elif "cb_h5" in low or low.endswith("_h5.weight"):
                cb60[28:60] = _read_dense_tensor(mv, shp, tid).float().reshape(32).numpy()
            elif "cb_t20" in low:
                cb_t20 = _read_dense_tensor(mv, shp, tid).float().reshape(4096).numpy()
            elif "cb_t3b2" in low:
                cb_t3b2 = _read_dense_tensor(mv, shp, tid).float().reshape(2048).numpy()
            elif "rlut16" in low:
                rlut16 = _read_dense_tensor(mv, shp, tid).float().reshape(16).numpy()
        finally:
            mv.release()

    rt.set_codebooks(cb60.tolist())
    if cb_t20 is not None or cb_t3b2 is not None:
        if rlut16 is not None:
            rt.set_trellis_codebooks(
                cb_t20.tolist() if cb_t20 is not None else None,
                cb_t3b2.tolist() if cb_t3b2 is not None else None,
                rlut16.tolist(),
            )
        else:
            rt.set_trellis_codebooks(
                cb_t20.tolist() if cb_t20 is not None else None,
                cb_t3b2.tolist() if cb_t3b2 is not None else None,
                [1.0] * 16,
            )
            rt.set_default_rlut16()


def _discover_mmproj_path(gguf_p: Path, mmproj_arg: Optional[Path | str]) -> Optional[Path]:
    if mmproj_arg is None:
        return None
    if isinstance(mmproj_arg, str):
        low = mmproj_arg.strip().lower()
        if low in ("", "none", "off", "false"):
            return None
        if low == "auto":
            cands = sorted(gguf_p.parent.glob("mmproj-*.gguf"))
            return cands[0] if cands else None
    p = Path(mmproj_arg).expanduser().resolve()
    _demand(p.is_file(), f"Companion mmproj GGUF not found: {p}")
    return p


def _load_mmproj_vision_tower(
    mmproj_p: Path,
    arch: str,
    meta_p: Path,
    rt: ConsumerRuntime,
    wb_dtype: WbDtype,
    act_dtype: torch.dtype,
    device: torch.device,
    opaque_mods: List[Any],
) -> Tuple[nn.Module, Any, mmap.mmap, Any]:
    """Load a WarpBit compressed vision tower (`mmproj-*.gguf`) using opaque C-ABI linear handles."""
    cfg_raw = json.loads((meta_p / "config.json").read_text(encoding="utf-8"))
    if arch == "qwen35":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        full_cfg = Qwen3_5Config(**cfg_raw)
        vcfg = full_cfg.vision_config
        vcfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            vis_model = Qwen3_5VisionModel(vcfg)
    else:
        try:
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig as _FullCfg
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel as _VisCls
        except ImportError:
            from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig as _FullCfg
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel as _VisCls

        full_cfg = _FullCfg.from_pretrained(str(meta_p))
        vcfg = full_cfg.vision_config
        vcfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            vis_model = _VisCls(vcfg)

    fh_v = mmproj_p.open("rb")
    mm_v = mmap.mmap(fh_v.fileno(), 0, access=mmap.ACCESS_READ)
    kv_v, data_base_v, tbl_v = _parse_gguf_v3(mm_v, mmproj_p.stat().st_size)

    # Upload 64-entry H6 codebook if present in mmproj
    for tn, (shp, tid, rel_off, nb) in tbl_v.items():
        if tn.startswith("warpbit.") and "h6" in tn.lower():
            mv = memoryview(mm_v)[data_base_v + rel_off : data_base_v + rel_off + nb]
            try:
                cb64 = _read_dense_tensor(mv, shp, tid).float().reshape(64).numpy()
            finally:
                mv.release()
            rt.set_codebook_h6(cb64.tolist())

    # Collect optional biases and orig_cols metadata for padded linears (e.g. 4304 -> 4320)
    bias_cache: Dict[str, torch.Tensor] = {}
    orig_cols_map: Dict[str, int] = {}
    for gname, (shp, tid, rel_off, nb) in tbl_v.items():
        if not gname.startswith("v."):
            continue
        sub = gname[2:]
        if sub.endswith(".orig_cols"):
            mv = memoryview(mm_v)[data_base_v + rel_off : data_base_v + rel_off + math.prod(shp) * 4]
            try:
                orig_cols_map[sub[: -len(".orig_cols")]] = int(_read_dense_tensor(mv, shp, tid).reshape(-1)[0].item())
            finally:
                mv.release()
        elif sub.endswith(".bias"):
            bpe = 4 if tid in (0, 26) else 2
            mv = memoryview(mm_v)[data_base_v + rel_off : data_base_v + rel_off + math.prod(shp) * bpe]
            try:
                bias_cache[sub[: -len(".bias")]] = _read_dense_tensor(mv, shp, tid).to(device=device, dtype=act_dtype).contiguous()
            finally:
                mv.release()

    for gname, (shp, tid, rel_off, nb) in tbl_v.items():
        if gname.startswith("warpbit.") or not gname.startswith("v."):
            continue
        sub = gname[2:]
        if sub.endswith(".orig_cols"):
            continue
        off = data_base_v + rel_off
        if tid in (0, 1, 30):
            if sub.endswith(".bias") and sub[: -len(".bias")] in orig_cols_map:
                continue
            bpe = 4 if tid == 0 else 2
            mv = memoryview(mm_v)[off : off + math.prod(shp) * bpe]
            try:
                ten = _read_dense_tensor(mv, shp, tid).to(device=device, dtype=act_dtype).contiguous()
            finally:
                mv.release()
            _assign_param_or_buf(vis_model, sub, ten)
        else:
            _demand(sub.endswith(".weight"), f"Unexpected quantized vision tensor: {gname}")
            mod_path = sub[: -len(".weight")]
            nr, nc = int(shp[0]), int(shp[1])
            orig_c = orig_cols_map.get(mod_path, nc)
            raw_np = np.frombuffer(mm_v, dtype=np.uint8, count=nb, offset=off)
            wh = rt.weight_create(
                ggml_tid=tid,
                raw_ptr=int(raw_np.ctypes.data),
                n_bytes=nb,
                out_features=nr,
                in_features=nc,
                rot_b=0,
                rs_host_ptr=0,
            )
            bias_g = bias_cache.pop(mod_path, None)
            mod = OpaqueWeightLinear(nc, nr, wh, rt, wb_dtype, act_dtype, bias=bias_g, orig_in_features=orig_c)
            opaque_mods.append(mod)
            _set_nested_attr(vis_model, mod_path, mod)

    # Materialize rotary pos emb buffers (inv_freq & original_inv_freq) on device
    for name, buf in list(vis_model.named_buffers()):
        if getattr(buf, "is_meta", False) and (
            name.endswith("rotary_pos_emb.inv_freq") or name.endswith("rotary_pos_emb.original_inv_freq")
        ):
            dim = int(vcfg.hidden_size) // int(vcfg.num_heads) // 2
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
            _assign_param_or_buf(vis_model, name, inv_freq)

    meta_left = [n for n, p in list(vis_model.named_parameters()) + list(vis_model.named_buffers()) if getattr(p, "is_meta", False)]
    _demand(len(meta_left) == 0, f"Unresolved vision meta tensors remain: {meta_left[:8]}")
    for p in vis_model.parameters():
        p.requires_grad_(False)
    vis_model.eval()
    return vis_model, full_cfg, mm_v, fh_v


def _load_multimodal_processor(meta_p: Path, tokenizer: Any) -> Any:
    """Load multimodal image+text processor without requiring optional server-only deps (e.g. xgrammar)."""
    from transformers import AutoImageProcessor, AutoProcessor

    try:
        return AutoProcessor.from_pretrained(str(meta_p), trust_remote_code=True)
    except ImportError:
        img_proc = AutoImageProcessor.from_pretrained(str(meta_p), trust_remote_code=False)
        vid_proc = None
        try:
            from transformers import AutoVideoProcessor

            vid_proc = AutoVideoProcessor.from_pretrained(str(meta_p), trust_remote_code=False)
        except Exception:
            vid_proc = None
        from transformers import Qwen3VLProcessor

        return Qwen3VLProcessor(
            image_processor=img_proc,
            tokenizer=tokenizer,
            video_processor=vid_proc,
            chat_template=getattr(tokenizer, "chat_template", None),
        )


def load_warpbit_llm(
    gguf_path: Path | str,
    meta_dir: Optional[Path | str] = None,
    vocab_device: str = "auto",
    head_device: str = "auto",
    library_path: Optional[Path | str] = None,
    mmproj_path: Optional[Path | str] = "auto",
) -> LoadedWarpBitLLM:
    """Load a compressed Qwen3.8-27B or Qwen4-35B-A3B WarpBit GGUF (and optional mmproj vision tower)."""
    t0 = time.perf_counter()
    gguf_p = Path(gguf_path).resolve()
    _demand(gguf_p.is_file(), f"GGUF file not found: {gguf_p}")
    meta_p = Path(meta_dir).resolve() if meta_dir else gguf_p.parent
    _demand((meta_p / "config.json").is_file(), f"config.json not found in {meta_p}; pass --meta-dir.")
    _demand(torch.cuda.is_available(), "CUDA / ROCm GPU is required for WarpBit native LLM execution.")

    device = torch.device("cuda:0")
    rt = ConsumerRuntime(
        lib_path=str(library_path) if library_path else None,
        w_scratch_bytes=200 * 1024 * 1024,
        x_rot_bytes=64 * 1024 * 1024,
        auto_download=True,
    )
    rt.require_llm_ext()
    wb_dtype, act_dtype = _active_wb_dtype(rt, device)
    verify_native_gdn_kernels_active(rt, wb_dtype, act_dtype)

    info = rt.device_info()
    total_vram_gib = float(info.total_vram_bytes) / (1024.0 ** 3)
    eff_vocab_dev = ("cpu" if total_vram_gib <= 14.5 else "gpu") if vocab_device == "auto" else vocab_device
    eff_head_dev = ("cpu" if total_vram_gib <= 14.5 else "gpu") if head_device == "auto" else head_device

    from transformers import AutoTokenizer

    tok_dir = meta_p
    if not (tok_dir / "tokenizer.json").is_file() and (tok_dir / "tokenizer-compat" / "tokenizer.json").is_file():
        tok_dir = tok_dir / "tokenizer-compat"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=(tok_dir == meta_p))

    fh = gguf_p.open("rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    kv, data_base, tbl = _parse_gguf_v3(mm, gguf_p.stat().st_size)
    arch = str(kv.get("general.architecture", "")).lower()
    _upload_embedded_codebooks(rt, mm, data_base, tbl)

    opaque_mods: List[Any] = []
    if arch == "qwen35":
        model, emb_w, lm_w = _load_qwen35_backbone(
            mm, data_base, kv, tbl, meta_p, rt, wb_dtype, act_dtype, device, eff_vocab_dev, eff_head_dev, opaque_mods
        )
    elif arch == "qwen4exp":
        model, emb_w, lm_w = _load_qwen4exp_backbone(
            mm, fh, data_base, kv, tbl, meta_p, rt, wb_dtype, act_dtype, device, eff_vocab_dev, eff_head_dev, opaque_mods
        )
    else:
        mm.close()
        fh.close()
        rt.close()
        raise RuntimeError(f"Unsupported GGUF architecture '{arch}'. Expected 'qwen35' or 'qwen4exp'.")

    vision_model: Optional[nn.Module] = None
    processor: Optional[Any] = None
    full_cfg: Optional[Any] = None
    mm_vis: Optional[mmap.mmap] = None
    fh_vis: Any = None
    resolved_mmproj = _discover_mmproj_path(gguf_p, mmproj_path)
    if resolved_mmproj is not None:
        vision_model, full_cfg, mm_vis, fh_vis = _load_mmproj_vision_tower(
            resolved_mmproj, arch, meta_p, rt, wb_dtype, act_dtype, device, opaque_mods
        )
        processor = _load_multimodal_processor(meta_p, tokenizer)

    torch.cuda.empty_cache()
    gc.collect()
    load_sec = time.perf_counter() - t0
    free_b, total_b = torch.cuda.mem_get_info(device)
    gpu_alloc = float(total_b - free_b) / (1024.0 ** 3)
    return LoadedWarpBitLLM(
        arch=arch,
        model=model,
        tokenizer=tokenizer,
        runtime=rt,
        embed_weight=emb_w,
        lm_head_weight=lm_w,
        device=device,
        act_dtype=act_dtype,
        vocab_device=eff_vocab_dev,
        head_device=eff_head_dev,
        load_sec=round(load_sec, 2),
        gpu_allocated_gib=round(gpu_alloc, 3),
        _opaque_mods=opaque_mods,
        vision_model=vision_model,
        processor=processor,
        full_config=full_cfg,
        mmproj_path=str(resolved_mmproj) if resolved_mmproj else None,
        _mm=mm,
        _fh=fh,
        _mm_vis=mm_vis,
        _fh_vis=fh_vis,
    )


def _load_qwen35_backbone(
    mm: mmap.mmap,
    data_base: int,
    kv: Dict[str, Any],
    tbl: Dict[str, Tuple[Tuple[int, ...], int, int, int]],
    meta_p: Path,
    rt: ConsumerRuntime,
    wb_dtype: WbDtype,
    act_dtype: torch.dtype,
    device: torch.device,
    vocab_device: str,
    head_device: str,
    opaque_mods: List[Any],
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    cfg_raw = json.loads((meta_p / "config.json").read_text(encoding="utf-8"))
    tcfg_d = dict(cfg_raw.get("text_config", cfg_raw))
    tcfg_d["model_type"] = "qwen3_5_text"
    tcfg = Qwen3_5TextConfig(**tcfg_d)
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen3_5TextModel(tcfg)

    rs_prefix = str(kv.get("warpbit.rs_seed_prefix", "wb_t250_rs_v54::"))
    bias_map = {
        "attn_q.bias": "self_attn.q_proj",
        "attn_k.bias": "self_attn.k_proj",
        "attn_v.bias": "self_attn.v_proj",
        "attn_output.bias": "self_attn.o_proj",
        "ffn_gate.bias": "mlp.gate_proj",
        "ffn_up.bias": "mlp.up_proj",
        "ffn_down.bias": "mlp.down_proj",
    }
    bias_cache: Dict[str, torch.Tensor] = {}
    for gname, (shp, tid, rel_off, n_bytes) in tbl.items():
        m = re.fullmatch(r"blk\.(\d+)\.(.+)", gname)
        if m and m.group(2) in bias_map:
            mv = memoryview(mm)[data_base + rel_off : data_base + rel_off + n_bytes]
            try:
                ten = _read_dense_tensor(mv, shp, tid).to(device=device, dtype=act_dtype).contiguous()
            finally:
                mv.release()
            bias_cache[f"layers.{int(m.group(1))}.{bias_map[m.group(2)]}"] = ten

    nq_map = {
        "attn_norm.weight": ("input_layernorm.weight", "norm_m1"),
        "post_attention_norm.weight": ("post_attention_layernorm.weight", "norm_m1"),
        "attn_q_norm.weight": ("self_attn.q_norm.weight", "norm_m1"),
        "attn_k_norm.weight": ("self_attn.k_norm.weight", "norm_m1"),
        "ssm_norm.weight": ("linear_attn.norm.weight", "f32"),
        "ssm_a": ("linear_attn.A_log", "ssm_a"),
        "ssm_dt.bias": ("linear_attn.dt_bias", "f32"),
        "ssm_conv1d.weight": ("linear_attn.conv1d.weight", "conv1d"),
        "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "act"),
        "ssm_beta.weight": ("linear_attn.in_proj_b.weight", "act"),
    }

    emb_w: Optional[torch.Tensor] = None
    lm_w: Optional[torch.Tensor] = None

    for gname, (shp, tid, rel_off, n_bytes) in tbl.items():
        if gname.startswith("warpbit."):
            continue
        off = data_base + rel_off
        if gname == "token_embd.weight":
            mv = memoryview(mm)[off : off + math.prod(shp) * 2]
            try:
                t_emb = _read_dense_tensor(mv, shp, tid)
            finally:
                mv.release()
            emb_w = t_emb.to(device=device, dtype=act_dtype).contiguous() if vocab_device == "gpu" else t_emb.contiguous()
            continue
        if gname == "output.weight":
            mv = memoryview(mm)[off : off + math.prod(shp) * 2]
            try:
                t_lm = _read_dense_tensor(mv, shp, tid)
            finally:
                mv.release()
            lm_w = t_lm.to(device=device, dtype=act_dtype).contiguous() if head_device == "gpu" else t_lm.contiguous()
            continue
        if gname == "output_norm.weight":
            mv = memoryview(mm)[off : off + math.prod(shp) * 4]
            try:
                ten = (_read_dense_tensor(mv, shp, tid).float() - 1.0).to(device=device, dtype=act_dtype)
            finally:
                mv.release()
            _assign_param_or_buf(model, "norm.weight", ten)
            continue

        m = re.fullmatch(r"blk\.(\d+)\.(.+)", gname)
        _demand(m is not None, f"Unexpected GGUF tensor: {gname}")
        li = int(m.group(1))
        sub = m.group(2)
        if sub in bias_map:
            continue
        if sub in nq_map:
            hf_leaf, kind = nq_map[sub]
            bpe = 4 if tid in (0, 26) else 2
            mv = memoryview(mm)[off : off + math.prod(shp) * bpe]
            try:
                ten = _read_dense_tensor(mv, shp, tid)
            finally:
                mv.release()
            if kind == "norm_m1":
                ten = (ten.float() - 1.0).to(act_dtype)
            elif kind == "ssm_a":
                ten = torch.log((-ten.float()).clamp_min(1e-12)).to(torch.float32)
            elif kind == "conv1d":
                ten = ten.float().unsqueeze(1).to(act_dtype)
            elif kind == "f32":
                ten = ten.to(torch.float32)
            else:
                ten = ten.to(act_dtype)
            _assign_param_or_buf(model, f"layers.{li}.{hf_leaf}", ten.to(device=device).contiguous())
            continue

        _demand(sub.endswith(".weight"), f"Unmapped layer tensor: {gname}")
        sn = sub[: -len(".weight")]
        hf_mod_path = f"layers.{li}.{sn}"
        orig_mod = _get_nested_attr(model, hf_mod_path)
        nr, nc = int(orig_mod.out_features), int(orig_mod.in_features)
        rs_host = _derive_randsign_f32(rs_prefix, hf_mod_path, nc)
        raw_np = np.frombuffer(mm, dtype=np.uint8, count=n_bytes, offset=off)
        handle = rt.weight_create(
            ggml_tid=tid,
            raw_ptr=int(raw_np.ctypes.data),
            n_bytes=n_bytes,
            out_features=nr,
            in_features=nc,
            rot_b=128,
            rs_host_ptr=int(rs_host.ctypes.data),
        )
        bias_g = bias_cache.pop(hf_mod_path, None)
        mod = OpaqueWeightLinear(nc, nr, handle, rt, wb_dtype, act_dtype, bias=bias_g)
        opaque_mods.append(mod)
        _set_nested_attr(model, hf_mod_path, mod)

    _demand(emb_w is not None and lm_w is not None, "Missing token_embd.weight or output.weight in GGUF.")
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=tcfg).to(device)
    model.embed_tokens = nn.Embedding(1, int(tcfg.hidden_size), dtype=act_dtype, device=device)
    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    _demand(len(meta_left) == 0, f"Unresolved meta tensors remain: {meta_left[:5]}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, emb_w, lm_w


def _load_qwen4exp_backbone(
    mm: mmap.mmap,
    fh: Any,
    data_base: int,
    kv: Dict[str, Any],
    tbl: Dict[str, Tuple[Tuple[int, ...], int, int, int]],
    meta_p: Path,
    rt: ConsumerRuntime,
    wb_dtype: WbDtype,
    act_dtype: torch.dtype,
    device: torch.device,
    vocab_device: str,
    head_device: str,
    opaque_mods: List[Any],
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Load Qwen4-35B-A3B MoE + mmap PLE table via opaque C-ABI handles."""
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig as _Q4Cfg
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextModel as _Q4Model,
            Qwen4MoeTextRotaryEmbedding as _Q4Rope,
            _build_layer_multipliers,
            _find_nth_prime_after,
        )
    except ImportError:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig as _Q4Cfg
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextModel as _Q4Model,
            Qwen4ExpTextRotaryEmbedding as _Q4Rope,
            _build_layer_multipliers,
            _find_nth_prime_after,
        )

    cfg = _Q4Cfg.from_pretrained(str(meta_p))
    tcfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    tcfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = _Q4Model(tcfg)

    model.rotary_emb = _Q4Rope(config=tcfg).to(device)

    # 1. Attach zero-copy mmap PLE table via opaque C-ABI
    ple_mod = model.layers[1].ple.ple_embedding
    n_heads_ng = (int(tcfg.ngram_size) - 1) * int(tcfg.heads_per_ngram)
    h_sizes: List[int] = []
    h_offs: List[int] = []
    tot_v = 0
    for hi in range(n_heads_ng):
        sz_h = _find_nth_prime_after(int(tcfg.ngram_vocab_size_base) - 1, hi + 1)
        h_sizes.append(sz_h)
        h_offs.append(tot_v)
        tot_v += sz_h
    ple_mod.register_buffer(
        "layer_multipliers",
        _build_layer_multipliers(int(tcfg.vocab_size), int(tcfg.ngram_size), 0, int(tcfg.seed)).to(device),
        persistent=True,
    )
    ple_mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(h_sizes, dtype=torch.long, device=device), persistent=True)
    ple_mod.register_buffer("ngram_heads_offsets", torch.tensor(h_offs, dtype=torch.long, device=device), persistent=True)

    sh_re = re.compile(r"^per_layer_token_embd\.shard_(\d{3})\..+$")
    sh_found: Dict[int, Tuple[Tuple[int, ...], int, int, int]] = {}
    for nm, info_t in tbl.items():
        m = sh_re.match(nm)
        if m:
            sh_found[int(m.group(1))] = info_t
    _demand(len(sh_found) > 0, "Missing per_layer_token_embd shards in Qwen4 GGUF.")
    n_sh = len(sh_found)
    rows_per_sh = int(sh_found[0][0][0])
    sh_tids = np.zeros(n_sh, dtype=np.int32)
    sh_rows = np.zeros(n_sh, dtype=np.int32)
    sh_ptrs = np.zeros(n_sh, dtype=np.uint64)
    sh_views: List[np.ndarray] = []
    for sid in range(n_sh):
        shp_s, tid_s, rel_s, nb_s = sh_found[sid]
        vw = np.frombuffer(mm, dtype=np.uint8, count=nb_s, offset=data_base + rel_s)
        sh_views.append(vw)
        sh_tids[sid] = int(tid_s)
        sh_rows[sid] = int(shp_s[0])
        sh_ptrs[sid] = int(vw.ctypes.data)

    hot_ids_ptr = 0
    hot_h8_ptr = 0
    n_hot = 0
    hot_ids_np: Optional[np.ndarray] = None
    hot_h8_vw: Optional[np.ndarray] = None
    if "per_layer_token_embd.hot_ids" in tbl and "per_layer_token_embd.hot_h8" in tbl:
        hi_shp, hi_tid, hi_rel, hi_nb = tbl["per_layer_token_embd.hot_ids"]
        hh_shp, _, hh_rel, hh_nb = tbl["per_layer_token_embd.hot_h8"]
        mv = memoryview(mm)[data_base + hi_rel : data_base + hi_rel + hi_nb]
        try:
            hot_ids_np = np.ascontiguousarray(_read_dense_tensor(mv, hi_shp, hi_tid).to(torch.int64).numpy(), dtype=np.int64)
        finally:
            mv.release()
        hot_h8_vw = np.frombuffer(mm, dtype=np.uint8, count=hh_nb, offset=data_base + hh_rel)
        hot_ids_ptr = int(hot_ids_np.ctypes.data)
        hot_h8_ptr = int(hot_h8_vw.ctypes.data)
        n_hot = int(hot_ids_np.shape[0])

    tbl_h = rt.table_create(
        rows_per_sh,
        n_sh,
        int(sh_tids.ctypes.data),
        int(sh_ptrs.ctypes.data),
        int(sh_rows.ctypes.data),
        hot_ids_ptr,
        n_hot,
        hot_h8_ptr,
    )
    ple_table = OpaqueMmapTable(tbl_h, rt, act_dtype, mm, fh)
    ple_table._keep_views = (sh_views, hot_ids_np, hot_h8_vw)  # type: ignore[attr-defined]
    opaque_mods.append(ple_table)
    if hasattr(ple_mod, "ngram_embedding"):
        ple_mod.ngram_embedding = ple_table
    else:
        ple_mod.embeddings = ple_table

    # 2. Load embeddings, output_norm, and all 40 layers (dense + routed MoE)
    emb_w: Optional[torch.Tensor] = None
    lm_w: Optional[torch.Tensor] = None
    for gname, target in (("token_embd.weight", "emb"), ("output.weight", "lm")):
        _demand(gname in tbl, f"Missing {gname} in Qwen4 GGUF.")
        shp, tid, rel, nb = tbl[gname]
        mv = memoryview(mm)[data_base + rel : data_base + rel + math.prod(shp) * 2]
        try:
            t_v = _read_dense_tensor(mv, shp, tid)
        finally:
            mv.release()
        if target == "emb":
            emb_w = t_v.to(device=device, dtype=act_dtype).contiguous() if vocab_device == "gpu" else t_v.contiguous()
        else:
            lm_w = t_v.to(device=device, dtype=act_dtype).contiguous() if head_device == "gpu" else t_v.contiguous()

    if "output_norm.weight" in tbl:
        shp, tid, rel, nb = tbl["output_norm.weight"]
        mv = memoryview(mm)[data_base + rel : data_base + rel + math.prod(shp) * 4]
        try:
            ten = (_read_dense_tensor(mv, shp, tid).float() - 1.0).to(device=device, dtype=act_dtype)
        finally:
            mv.release()
        _assign_param_or_buf(model, "norm.weight", ten)

    if "output_hc_norm.weight" in tbl:
        shp, tid, rel, _ = tbl["output_hc_norm.weight"]
        mv = memoryview(mm)[data_base + rel : data_base + rel + math.prod(shp) * 4]
        try:
            oh_norm = (_read_dense_tensor(mv, shp, tid).float() - 1.0).to(device=device, dtype=act_dtype)
        finally:
            mv.release()
        _assign_param_or_buf(model, "hyper_connection_mixer.hc_norm.weight", oh_norm)

    for gnm, hfnm in (
        ("output_hc_down.weight", "hyper_connection_mixer.input_mix_weight_down"),
        ("output_hc_up.weight", "hyper_connection_mixer.input_mix_weight_up"),
    ):
        if gnm in tbl:
            shp, tid, rel, nb = tbl[gnm]
            nr, nc = int(shp[0]), int(shp[1])
            raw_np = np.frombuffer(mm, dtype=np.uint8, count=nb, offset=data_base + rel)
            wh = rt.weight_create(tid, int(raw_np.ctypes.data), nb, nr, nc, 128, 0)
            mod = OpaqueWeightLinear(nc, nr, wh, rt, wb_dtype, act_dtype)
            opaque_mods.append(mod)
            _set_nested_attr(model, hfnm, mod)

    dense_q_map = {
        "hc_attn_down.weight": ("attn_hyper_connection.input_mix_weight_down", "hc_attn_down"),
        "hc_attn_up.weight": ("attn_hyper_connection.input_mix_weight_up", "hc_attn_up"),
        "hc_attn_inject.weight": ("attn_hyper_connection.block_inject_weight", "hc_attn_inject"),
        "hc_ffn_down.weight": ("mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down"),
        "hc_ffn_up.weight": ("mlp_hyper_connection.input_mix_weight_up", "hc_ffn_up"),
        "hc_ffn_inject.weight": ("mlp_hyper_connection.block_inject_weight", "hc_ffn_inject"),
        "attn_qkv.weight": ("linear_attn.in_proj_qkv", "attn_qkv"),
        "attn_gate.weight": ("linear_attn.in_proj_z", "attn_gate"),
        "ssm_out.weight": ("linear_attn.out_proj", "gdn_out"),
        "attn_q.weight": ("self_attn.q_proj", "fa_q"),
        "attn_k.weight": ("self_attn.k_proj", "fa_k"),
        "attn_v.weight": ("self_attn.v_proj", "fa_v"),
        "attn_output.weight": ("self_attn.o_proj", "fa_o"),
        "ffn_gate_shexp.weight": ("mlp.shared_expert.gate_proj", "sh_g"),
        "ffn_up_shexp.weight": ("mlp.shared_expert.up_proj", "sh_u"),
        "ffn_down_shexp.weight": ("mlp.shared_expert.down_proj", "sh_d"),
    }
    nq_map = {
        "hc_attn_norm.weight": ("attn_hyper_connection.hc_norm.weight", "norm_m1"),
        "hc_ffn_norm.weight": ("mlp_hyper_connection.hc_norm.weight", "norm_m1"),
        "attn_q_norm.weight": ("self_attn.q_norm.weight", "norm_m1"),
        "attn_k_norm.weight": ("self_attn.k_norm.weight", "norm_m1"),
        "indexer.qk_proj.weight": ("self_attn.indexer.index_qk_proj.weight", "act"),
        "indexer.q_norm.weight": ("self_attn.indexer.q_layernorm.weight", "norm_m1"),
        "indexer.k_norm.weight": ("self_attn.indexer.k_layernorm.weight", "norm_m1"),
        "ssm_beta.weight": ("linear_attn.in_proj_b.weight", "act"),
        "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "act"),
        "ssm_conv1d.weight": ("linear_attn.conv1d.weight", "conv1d"),
        "ssm_a": ("linear_attn.A_log", "ssm_a_to_alog"),
        "ssm_dt.bias": ("linear_attn.dt_bias", "f32"),
        "ssm_norm.weight": ("linear_attn.norm.weight", "f32"),
        "ple_conv1d.weight": ("ple.conv1d.weight", "conv1d"),
        "ple_key.weight": ("ple.key_proj.weight", "act"),
        "ple_value.weight": ("ple.value_proj.weight", "act"),
        "ple_norm_conv.weight": ("ple.norm_conv.weight", "norm_m1"),
        "ple_norm_key.weight": ("ple.norm_key.weight", "norm_m1"),
        "ple_norm_query.weight": ("ple.norm_query.weight", "norm_m1"),
        "ffn_gate_inp.weight": ("mlp.gate.weight", "act"),
        "ffn_gate_inp_shexp.weight": ("mlp.shared_expert_gate.weight", "shexp_gate"),
    }

    n_layers = int(tcfg.num_hidden_layers)
    n_exp = int(tcfg.num_experts)
    d_ff = int(tcfg.moe_intermediate_size)
    d_in = int(tcfg.hidden_size)
    exp_code_to_ggml = {0: 69, 1: 70, 2: 74, 3: 72, 4: 65, 5: 68}
    exp_code_to_name = {0: "H4", 1: "H5", 2: "H6", 3: "H8", 4: "T20", 5: "T3B2"}

    for li in range(n_layers):
        pfx = f"blk.{li}."
        for sub, (hf_leaf, mk) in dense_q_map.items():
            gname = pfx + sub
            if gname not in tbl:
                continue
            shp, tid, rel, nb = tbl[gname]
            nr, nc = int(shp[0]), int(shp[1])
            rs_host = _derive_randsign_f32("wb_sp02e::", f"q4v2_L{li}_{mk}", nc)
            raw_np = np.frombuffer(mm, dtype=np.uint8, count=nb, offset=data_base + rel)
            wh = rt.weight_create(tid, int(raw_np.ctypes.data), nb, nr, nc, 128, int(rs_host.ctypes.data))
            mod = OpaqueWeightLinear(nc, nr, wh, rt, wb_dtype, act_dtype)
            opaque_mods.append(mod)
            _set_nested_attr(model, f"layers.{li}.{hf_leaf}", mod)

        for sub, (hf_leaf, kind) in nq_map.items():
            gname = pfx + sub
            if gname not in tbl:
                continue
            shp, tid, rel, _ = tbl[gname]
            bpe = 4 if tid in (0, 26) else 2
            mv = memoryview(mm)[data_base + rel : data_base + rel + math.prod(shp) * bpe]
            try:
                ten = _read_dense_tensor(mv, shp, tid)
            finally:
                mv.release()
            if kind == "norm_m1":
                ten = (ten.float() - 1.0).to(act_dtype)
            elif kind == "conv1d":
                ten = ten.float().unsqueeze(1).to(act_dtype)
            elif kind == "shexp_gate":
                ten = ten.reshape(1, -1).to(act_dtype)
            elif kind == "ssm_a_to_alog":
                ten = torch.log((-ten.float()).clamp_min(1e-30)).to(torch.float32)
            elif kind == "f32":
                ten = ten.to(torch.float32)
            else:
                ten = ten.to(act_dtype)
            _assign_param_or_buf(model, f"layers.{li}.{hf_leaf}", ten.to(device=device).contiguous())
        gu_tv_s, gu_tv_t, gu_tv_r, _ = tbl[pfx + "ffn_gu_exp_tier"]
        gu_ov_s, gu_ov_t, gu_ov_r, _ = tbl[pfx + "ffn_gu_exp_order"]
        dn_tv_s, dn_tv_t, dn_tv_r, _ = tbl[pfx + "ffn_dn_exp_tier"]
        dn_ov_s, dn_ov_t, dn_ov_r, _ = tbl[pfx + "ffn_dn_exp_order"]

        def _read_i32(rel: int, shp: Tuple[int, ...], tid: int) -> np.ndarray:
            mv = memoryview(mm)[data_base + rel : data_base + rel + n_exp * 4]
            try:
                return np.ascontiguousarray(_read_dense_tensor(mv, shp, tid).to(torch.int32).numpy(), dtype=np.int32)
            finally:
                mv.release()

        gu_raw = _read_i32(gu_tv_r, gu_tv_s, gu_tv_t)
        gu_ord = _read_i32(gu_ov_r, gu_ov_s, gu_ov_t)
        dn_raw = _read_i32(dn_tv_r, dn_tv_s, dn_tv_t)
        dn_ord = _read_i32(dn_ov_r, dn_ov_s, dn_ov_t)
        gu_ggml = np.ascontiguousarray([exp_code_to_ggml[int(v)] for v in gu_raw], dtype=np.int32)
        dn_ggml = np.ascontiguousarray([exp_code_to_ggml[int(v)] for v in dn_raw], dtype=np.int32)

        roles_l: List[int] = []
        tids_l: List[int] = []
        cnts_l: List[int] = []
        ptrs_l: List[int] = []
        lens_l: List[int] = []
        shard_bufs: List[np.ndarray] = []
        for code, tname in exp_code_to_name.items():
            gtid = exp_code_to_ggml[code]
            for role, pat, raw_arr in (
                (0, f"{pfx}ffn_gate_exps.{tname}", gu_raw),
                (1, f"{pfx}ffn_up_exps.{tname}", gu_raw),
                (2, f"{pfx}ffn_down_exps.{tname}", dn_raw),
            ):
                if pat in tbl:
                    _, _, rel_e, nb_e = tbl[pat]
                    cnt = int(np.sum(raw_arr == code))
                    vw = np.frombuffer(mm, dtype=np.uint8, count=nb_e, offset=data_base + rel_e)
                    shard_bufs.append(vw)
                    roles_l.append(role)
                    tids_l.append(gtid)
                    cnts_l.append(cnt)
                    ptrs_l.append(int(vw.ctypes.data))
                    lens_l.append(int(nb_e))

        rs_gu = _derive_randsign_f32("wb_sp02e::", f"q4v2_L{li}_moe_gu", d_in)
        rs_dn = _derive_randsign_f32("wb_sp02e::", f"q4v2_L{li}_moe_dn", d_ff)
        roles_np = np.ascontiguousarray(roles_l, dtype=np.int32)
        tids_np = np.ascontiguousarray(tids_l, dtype=np.int32)
        cnts_np = np.ascontiguousarray(cnts_l, dtype=np.int32)
        ptrs_np = np.ascontiguousarray(ptrs_l, dtype=np.uint64)
        lens_np = np.ascontiguousarray(lens_l, dtype=np.uint64)
        moe_h = rt.moe_create(
            n_exp,
            d_ff,
            d_in,
            2048,
            512,
            int(rs_gu.ctypes.data),
            int(rs_dn.ctypes.data),
            int(gu_ggml.ctypes.data),
            int(dn_ggml.ctypes.data),
            int(gu_ord.ctypes.data),
            int(dn_ord.ctypes.data),
            len(roles_l),
            int(roles_np.ctypes.data),
            int(tids_np.ctypes.data),
            int(cnts_np.ctypes.data),
            int(ptrs_np.ctypes.data),
            int(lens_np.ctypes.data),
        )
        moe_mod = OpaqueMoEExperts(n_exp, d_ff, d_in, moe_h, rt, wb_dtype, act_dtype)
        opaque_mods.append(moe_mod)
        _set_nested_attr(model, f"layers.{li}.mlp.experts", moe_mod)

    _demand(emb_w is not None and lm_w is not None, "Missing Qwen4 embeddings.")
    model.embed_tokens = nn.Embedding(1, d_in, dtype=act_dtype, device=device)
    meta_left = [
        n
        for n, p in list(model.named_parameters()) + list(model.named_buffers())
        if getattr(p, "is_meta", False)
    ]
    _demand(len(meta_left) == 0, f"Unresolved Qwen4 meta tensors remain: {meta_left[:8]}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, emb_w, lm_w
