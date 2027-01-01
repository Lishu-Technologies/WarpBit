# SPDX-License-Identifier: Apache-2.0
"""Thin framework integration helpers (GGUF header inspection & PyTorch/Diffusers/ComfyUI linear shell).

All actual tensor compute dispatches directly into the native C-ABI runtime
(`ConsumerRuntime`); this module contains zero quantization math and zero
degraded fallback paths.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from .loader import ConsumerRuntime, WbDtype, WbTier

GGUF_MAGIC = b"GGUF"

# GGUF metadata value type IDs (standard GGUF v2/v3 specification)
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    _GGUF_TYPE_UINT8: ("<B", 1),
    _GGUF_TYPE_INT8: ("<b", 1),
    _GGUF_TYPE_UINT16: ("<H", 2),
    _GGUF_TYPE_INT16: ("<h", 2),
    _GGUF_TYPE_UINT32: ("<I", 4),
    _GGUF_TYPE_INT32: ("<i", 4),
    _GGUF_TYPE_FLOAT32: ("<f", 4),
    _GGUF_TYPE_BOOL: ("<?", 1),
    _GGUF_TYPE_UINT64: ("<Q", 8),
    _GGUF_TYPE_INT64: ("<q", 8),
    _GGUF_TYPE_FLOAT64: ("<d", 8),
}


@dataclass(frozen=True)
class GGUFHeaderSummary:
    path: str
    file_size_bytes: int
    version: int
    tensor_count: int
    kv_count: int
    metadata_preview: Dict[str, object]


def _read_exact(fp, n: int) -> bytes:
    buf = fp.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF header (needed {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_string(fp) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(fp, 8))
    if slen > 16 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {slen}")
    return _read_exact(fp, slen).decode("utf-8", errors="replace")


def _read_gguf_value(fp, vtype: int, keep_arrays: bool = False) -> object:
    if vtype in _SCALAR_FMTS:
        fmt, size = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(fp)
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type in _SCALAR_FMTS and not keep_arrays:
            _, size = _SCALAR_FMTS[elem_type]
            fp.seek(size * count, 1)
            return f"<array type={elem_type} len={count}>"
        items = [_read_gguf_value(fp, elem_type, keep_arrays=False) for _ in range(count)]
        return items if keep_arrays else f"<array type={elem_type} len={count}>"
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_header(model_path: str, max_kv_preview: int = 32) -> GGUFHeaderSummary:
    """Parse a GGUF file header cleanly without loading tensor payloads into RAM."""
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        preview: Dict[str, object] = {}
        for idx in range(kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            val = _read_gguf_value(fp, vtype, keep_arrays=False)
            if idx < max_kv_preview:
                preview[key] = val

    return GGUFHeaderSummary(
        path=str(path),
        file_size_bytes=path.stat().st_size,
        version=int(version),
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        metadata_preview=preview,
    )


def create_torch_linear_module(
    runtime: ConsumerRuntime,
    tier: WbTier,
    out_features: int,
    in_features: int,
    weight_payload,
    scales=None,
    rot_signs=None,
    rot_block: int = 0,
    bias=None,
):
    """Build a thin PyTorch `nn.Module` shell dispatching straight to `ConsumerRuntime`.

    Suitable for drop-in linear replacement in PyTorch, Diffusers, and ComfyUI pipelines
    with optional runtime LoRA attachment (`attach_runtime_lora`) without merging weights.
    """
    import torch
    import torch.nn as nn

    class WarpBitLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._rt = runtime
            self.tier = tier
            self.out_features = int(out_features)
            self.in_features = int(in_features)
            self.rot_block = int(rot_block)
            self.register_buffer("weight_payload", weight_payload.contiguous(), persistent=True)
            self.register_buffer("scales", scales.contiguous() if scales is not None else None, persistent=True)
            self.register_buffer(
                "rot_signs", rot_signs.contiguous() if rot_signs is not None else None, persistent=True
            )
            self.register_buffer("bias", bias.contiguous() if bias is not None else None, persistent=True)
            self._lora_adapters = []

        def attach_runtime_lora(self, lora_down, lora_up, alpha: float = 1.0) -> None:
            """Attach an unmerged runtime LoRA branch evaluated alongside the compressed base linear."""
            self._lora_adapters.append((lora_down, lora_up, float(alpha)))

        def clear_runtime_loras(self) -> None:
            self._lora_adapters.clear()

        def forward(self, x):
            if not x.is_cuda:
                raise RuntimeError("WarpBitLinear requires a CUDA or ROCm/HIP GPU tensor.")
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features).contiguous()
            m = int(x2d.shape[0])
            if x2d.dtype == torch.float16:
                wb_dt = WbDtype.FP16
            elif x2d.dtype == torch.bfloat16:
                wb_dt = WbDtype.BF16
            else:
                raise TypeError(f"WarpBitLinear expects float16 or bfloat16 activations, got {x2d.dtype}")

            stream = torch.cuda.current_stream(x2d.device)
            self._rt.set_stream(int(stream.cuda_stream))
            y2d = torch.empty((m, self.out_features), device=x2d.device, dtype=x2d.dtype)
            bias_use = None
            if self.bias is not None:
                bias_use = self.bias if self.bias.dtype == x2d.dtype else self.bias.to(dtype=x2d.dtype).contiguous()
            bias_ptr = int(bias_use.data_ptr()) if bias_use is not None else 0

            if self.tier in (WbTier.T20, WbTier.T3B2):
                rs_ptr = int(self.rot_signs.data_ptr()) if self.rot_signs is not None else 0
                self._rt.trellis_linear_ptrs(
                    dtype=wb_dt,
                    tier=self.tier,
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    x_ptr=int(x2d.data_ptr()),
                    rs_ptr=rs_ptr,
                    rot_b=self.rot_block,
                    raw_tiles_ptr=int(self.weight_payload.data_ptr()),
                    bias_ptr=bias_ptr,
                    y_ptr=int(y2d.data_ptr()),
                )
            else:
                if self.scales is None:
                    raise RuntimeError("Group-32 WarpBit tiers require a non-null `scales` tensor.")
                self._rt.g32_linear_ptrs(
                    dtype=wb_dt,
                    tier=self.tier,
                    m=m,
                    n=self.out_features,
                    k=self.in_features,
                    x_ptr=int(x2d.data_ptr()),
                    pay_ptr=int(self.weight_payload.data_ptr()),
                    sc_ptr=int(self.scales.data_ptr()),
                    bias_ptr=bias_ptr,
                    y_ptr=int(y2d.data_ptr()),
                )

            for lora_down, lora_up, alpha in self._lora_adapters:
                ld = lora_down if lora_down.dtype == x2d.dtype else lora_down.to(dtype=x2d.dtype)
                lu = lora_up if lora_up.dtype == x2d.dtype else lora_up.to(dtype=x2d.dtype)
                y2d = y2d + alpha * ((x2d @ ld.t()) @ lu.t())

            return y2d.reshape(*orig_shape[:-1], self.out_features)

    return WarpBitLinear()
