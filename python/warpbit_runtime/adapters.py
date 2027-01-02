# SPDX-License-Identifier: Apache-2.0
"""Thin framework integration helpers (GGUF header inspection & PyTorch/Diffusers/ComfyUI linear shell).

All actual tensor compute dispatches directly into the native C-ABI runtime
(`ConsumerRuntime`); this module contains zero quantization math and zero
degraded fallback paths.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


@dataclass
class _StreamLayerEntry:
    pay_cpu: object
    sc_cpu: object
    rs_cpu: object
    pay_nbytes: int
    sc_numel: int
    rs_numel: int


class PinnedStreamEngine:
    """Double-buffered pinned-RAM -> GPU per-layer streaming pool (zero hot-path mallocs).

    Keeps only 2 reusable GPU staging slots sized to the single largest linear layer
    and overlaps H2D DMA of layer `i+1` on a dedicated copy stream with native kernel
    compute of layer `i` on the current compute stream.
    """

    def __init__(self, device: str | object = "cuda", num_slots: int = 2) -> None:
        import torch

        if num_slots < 2:
            raise ValueError("PinnedStreamEngine requires at least 2 staging slots.")
        self.device = torch.device(device)
        self.num_slots = int(num_slots)
        self._entries: List[_StreamLayerEntry] = []
        self._max_pay_bytes = 0
        self._max_sc_numel = 0
        self._max_rs_numel = 0
        self._allocated = False
        self._pay_slots: List[torch.Tensor] = []
        self._sc_slots: List[Optional[torch.Tensor]] = []
        self._rs_slots: List[Optional[torch.Tensor]] = []
        self._slot_owner: List[int] = [-1] * self.num_slots
        self._h2d_done: List[torch.cuda.Event] = []
        self._compute_done: List[torch.cuda.Event] = []
        self._copy_stream: Optional[torch.cuda.Stream] = None
        self._next_slot = 0

    def register_layer(self, pay_cpu, sc_cpu=None, rs_cpu=None) -> int:
        """Register a pinned CPU quantized linear and return its stable layer index."""
        import torch

        if not isinstance(pay_cpu, torch.Tensor):
            raise TypeError("PinnedStreamEngine.register_layer expects a torch.Tensor payload.")
        pay_pin = pay_cpu.contiguous().view(-1)
        if not pay_pin.is_pinned() and self.device.type == "cuda":
            pay_pin = pay_pin.pin_memory()
        sc_pin = None
        if sc_cpu is not None:
            sc_pin = sc_cpu.contiguous().view(-1)
            if not sc_pin.is_pinned() and self.device.type == "cuda":
                sc_pin = sc_pin.pin_memory()
        rs_pin = None
        if rs_cpu is not None:
            rs_pin = rs_cpu.contiguous().view(-1)
            if not rs_pin.is_pinned() and self.device.type == "cuda":
                rs_pin = rs_pin.pin_memory()

        pay_nbytes = int(pay_pin.numel() * pay_pin.element_size())
        sc_numel = int(sc_pin.numel()) if sc_pin is not None else 0
        rs_numel = int(rs_pin.numel()) if rs_pin is not None else 0
        self._max_pay_bytes = max(self._max_pay_bytes, pay_nbytes)
        self._max_sc_numel = max(self._max_sc_numel, sc_numel)
        self._max_rs_numel = max(self._max_rs_numel, rs_numel)

        idx = len(self._entries)
        self._entries.append(
            _StreamLayerEntry(
                pay_cpu=pay_pin.view(torch.uint8) if pay_pin.dtype != torch.uint8 else pay_pin,
                sc_cpu=sc_pin,
                rs_cpu=rs_pin,
                pay_nbytes=pay_nbytes,
                sc_numel=sc_numel,
                rs_numel=rs_numel,
            )
        )
        return idx

    @property
    def num_layers(self) -> int:
        return len(self._entries)

    @property
    def staging_bytes(self) -> int:
        sc_b = self._max_sc_numel * 2
        rs_b = self._max_rs_numel * 4
        return self.num_slots * (self._max_pay_bytes + sc_b + rs_b)

    def allocate_slots(self) -> None:
        """Pre-allocate the 2 GPU ping-pong staging buffers once (zero forward mallocs)."""
        import torch

        if self._allocated or not self._entries:
            return
        if self.device.type != "cuda":
            raise RuntimeError("PinnedStreamEngine requires a CUDA/ROCm GPU device.")
        self._copy_stream = torch.cuda.Stream(device=self.device)
        sc_dtype = torch.float16
        for ent in self._entries:
            if ent.sc_cpu is not None:
                sc_dtype = ent.sc_cpu.dtype
                break
        self._pay_slots = [
            torch.empty((max(1, self._max_pay_bytes),), dtype=torch.uint8, device=self.device)
            for _ in range(self.num_slots)
        ]
        self._sc_slots = [
            (torch.empty((self._max_sc_numel,), dtype=sc_dtype, device=self.device) if self._max_sc_numel > 0 else None)
            for _ in range(self.num_slots)
        ]
        self._rs_slots = [
            (
                torch.empty((self._max_rs_numel,), dtype=torch.float32, device=self.device)
                if self._max_rs_numel > 0
                else None
            )
            for _ in range(self.num_slots)
        ]
        self._h2d_done = [torch.cuda.Event() for _ in range(self.num_slots)]
        self._compute_done = [torch.cuda.Event() for _ in range(self.num_slots)]
        self._slot_owner = [-1] * self.num_slots
        self._next_slot = 0
        self._allocated = True

    def _enqueue_h2d(self, layer_idx: int, slot: int) -> None:
        import torch

        ent = self._entries[layer_idx]
        cs = self._copy_stream
        cs.wait_event(self._compute_done[slot])
        with torch.cuda.stream(cs):
            self._pay_slots[slot][: ent.pay_nbytes].copy_(ent.pay_cpu, non_blocking=True)
            if ent.sc_cpu is not None and self._sc_slots[slot] is not None:
                self._sc_slots[slot][: ent.sc_numel].copy_(ent.sc_cpu, non_blocking=True)
            if ent.rs_cpu is not None and self._rs_slots[slot] is not None:
                self._rs_slots[slot][: ent.rs_numel].copy_(ent.rs_cpu, non_blocking=True)
            self._h2d_done[slot].record(cs)
        self._slot_owner[slot] = layer_idx

    def acquire_and_prefetch(self, layer_idx: int, compute_stream):
        """Ensure `layer_idx` is staged in a GPU slot on `compute_stream`, and prefetch `layer_idx + 1`."""
        if not self._allocated:
            self.allocate_slots()

        # Check if already prefetched into a slot
        slot = -1
        for s_idx, owner in enumerate(self._slot_owner):
            if owner == layer_idx:
                slot = s_idx
                break

        if slot < 0:
            slot = self._next_slot
            self._next_slot = (self._next_slot + 1) % self.num_slots
            self._enqueue_h2d(layer_idx, slot)
        else:
            self._next_slot = (slot + 1) % self.num_slots

        compute_stream.wait_event(self._h2d_done[slot])

        # Async ping-pong prefetch of the next layer into the alternate slot
        if len(self._entries) > 1:
            next_idx = (layer_idx + 1) % len(self._entries)
            if next_idx not in self._slot_owner:
                pf_slot = (slot + 1) % self.num_slots
                self._enqueue_h2d(next_idx, pf_slot)

        ent = self._entries[layer_idx]
        pay_gpu = self._pay_slots[slot][: ent.pay_nbytes]
        sc_gpu = self._sc_slots[slot][: ent.sc_numel] if (ent.sc_cpu is not None and self._sc_slots[slot] is not None) else None
        rs_gpu = self._rs_slots[slot][: ent.rs_numel] if (ent.rs_cpu is not None and self._rs_slots[slot] is not None) else None
        return slot, pay_gpu, sc_gpu, rs_gpu

    def release(self, slot: int, compute_stream) -> None:
        """Signal that `compute_stream` has finished launching kernels reading `slot`."""
        self._compute_done[slot].record(compute_stream)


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
    stream_engine: Optional[PinnedStreamEngine] = None,
):
    """Build a thin PyTorch `nn.Module` shell dispatching straight to `ConsumerRuntime`.

    When `stream_engine` is provided, quantized payloads live in pinned CPU RAM
    (NOT registered as GPU buffers, so `model.to(cuda)` never pulls them onto VRAM)
    and stream per layer through `stream_engine`'s double-buffered GPU staging slots.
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
            self._stream_engine = stream_engine
            self._stream_idx = -1
            if stream_engine is not None:
                self._stream_idx = stream_engine.register_layer(
                    pay_cpu=weight_payload,
                    sc_cpu=scales,
                    rs_cpu=rot_signs,
                )
                self._is_streaming = True
            else:
                self._is_streaming = False
                self.register_buffer("weight_payload", weight_payload.contiguous(), persistent=True)
                self.register_buffer("scales", scales.contiguous() if scales is not None else None, persistent=True)
                self.register_buffer(
                    "rot_signs", rot_signs.contiguous() if rot_signs is not None else None, persistent=True
                )
            self.register_buffer("bias", bias.contiguous() if bias is not None else None, persistent=True)
            self._lora_adapters = []

        @property
        def is_streaming(self) -> bool:
            return self._is_streaming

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

            stream_slot = -1
            if self._stream_engine is not None:
                stream_slot, pay_ten, sc_ten, rs_ten = self._stream_engine.acquire_and_prefetch(
                    self._stream_idx, stream
                )
            else:
                pay_ten = self.weight_payload
                sc_ten = self.scales
                rs_ten = self.rot_signs

            try:
                if self.tier in (WbTier.T20, WbTier.T3B2):
                    rs_ptr = int(rs_ten.data_ptr()) if rs_ten is not None else 0
                    self._rt.trellis_linear_ptrs(
                        dtype=wb_dt,
                        tier=self.tier,
                        m=m,
                        n=self.out_features,
                        k=self.in_features,
                        x_ptr=int(x2d.data_ptr()),
                        rs_ptr=rs_ptr,
                        rot_b=self.rot_block,
                        raw_tiles_ptr=int(pay_ten.data_ptr()),
                        bias_ptr=bias_ptr,
                        y_ptr=int(y2d.data_ptr()),
                    )
                else:
                    if sc_ten is None:
                        raise RuntimeError("Group-32 WarpBit tiers require a non-null `scales` tensor.")
                    self._rt.g32_linear_ptrs(
                        dtype=wb_dt,
                        tier=self.tier,
                        m=m,
                        n=self.out_features,
                        k=self.in_features,
                        x_ptr=int(x2d.data_ptr()),
                        pay_ptr=int(pay_ten.data_ptr()),
                        sc_ptr=int(sc_ten.data_ptr()),
                        bias_ptr=bias_ptr,
                        y_ptr=int(y2d.data_ptr()),
                    )
            finally:
                if self._stream_engine is not None and stream_slot >= 0:
                    self._stream_engine.release(stream_slot, stream)

            for lora_down, lora_up, alpha in self._lora_adapters:
                ld = lora_down if lora_down.dtype == x2d.dtype else lora_down.to(dtype=x2d.dtype)
                lu = lora_up if lora_up.dtype == x2d.dtype else lora_up.to(dtype=x2d.dtype)
                y2d = y2d + alpha * ((x2d @ ld.t()) @ lu.t())

            return y2d.reshape(*orig_shape[:-1], self.out_features)

    return WarpBitLinear()
