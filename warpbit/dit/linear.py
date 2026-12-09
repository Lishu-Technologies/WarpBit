"""Drop-in WarpBit-H4 (4.125-bit) and WarpBit-T2.5 (2.625-bit) nn.Linear modules for DiT models.

Designed specifically for Large-M spatiotemporal Diffusion Transformers (Wan2.2/2.1, HunyuanVideo,
LTX-Video, FLUX, CogVideoX):
  - Shares ONE reusable FP16 weight scratch buffer across the entire DiT (~141 MB for Wan 14B)
  - Zero per-layer FP16 allocation spikes
  - Zero-shared-memory warp-shuffle Block-128 FWHT + zero-LUT register unpack -> peak Tensor Core GEMM
  - Automatic BF16/FP16 activation dynamic-range guard (prevents FP16 overflow on extreme DiT spikes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import get_h4_lib, get_t25_lib


class _DiTScratchPool:
    """Single reusable GPU scratch pool shared across all WarpBit-DiT linear layers."""

    def __init__(self) -> None:
        self._w_buf: torch.Tensor | None = None
        self._x_buf: torch.Tensor | None = None

    def get_w(self, rows: int, k: int, device: torch.device) -> torch.Tensor:
        need = rows * k
        if self._w_buf is None or self._w_buf.device != device or self._w_buf.numel() < need:
            self._w_buf = torch.empty(need, dtype=torch.float16, device=device)
        return self._w_buf[:need].view(rows, k)

    def get_x(self, m: int, k: int, device: torch.device) -> torch.Tensor:
        need = m * k
        if self._x_buf is None or self._x_buf.device != device or self._x_buf.numel() < need:
            self._x_buf = torch.empty(need, dtype=torch.float16, device=device)
        return self._x_buf[:need].view(m, k)

    def clear(self) -> None:
        self._w_buf = None
        self._x_buf = None


_SCRATCH = _DiTScratchPool()


def clear_dit_scratch() -> None:
    """Release the shared DiT scratch buffers."""
    _SCRATCH.clear()


def _prep_fp16_with_guard(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert activations to contiguous FP16 with automatic dynamic-range rescaling if needed."""
    if x_2d.dtype == torch.float16:
        return x_2d.contiguous(), None
    # For BF16/FP32 activations: guard against rare DiT spikes > 32768 (FWHT can amplify up to sqrt(128))
    amax = x_2d.abs().amax()
    # Stay completely asynchronous on GPU (zero CPU sync!) using torch.where
    scale = torch.where(amax > 4096.0, amax / 2048.0, torch.ones_like(amax))
    x_f16 = (x_2d / scale).to(torch.float16).contiguous()
    return x_f16, scale


class WarpBitH4DiTLinear(nn.Module):
    """4.125-bit WarpBit-H4 (Block-128 FWHT + Zero-LUT lop3.b32 Tiled INT4) drop-in Linear for DiTs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if out_features % 16 != 0 or in_features % 128 != 0:
            raise ValueError(f"WarpBitH4DiTLinear requires rows%16==0 and k%128==0, got {(out_features, in_features)}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "h4_qt",
            torch.empty((out_features // 16, in_features // 128, 2, 32, 4), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "h4_s",
            torch.empty((out_features, in_features // 128), dtype=torch.float16, device=device),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16, device=device))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        k = self.in_features
        rows = self.out_features
        m = x.numel() // k
        x_2d = x.reshape(m, k)

        x_f16, dyn_scale = _prep_fp16_with_guard(x_2d)
        lib = get_h4_lib()
        stream = torch.cuda.current_stream(x.device).cuda_stream

        x_rot = _SCRATCH.get_x(m, k, x.device)
        lib.launch_h4_fwht128_fp16(x_f16.data_ptr(), x_rot.data_ptr(), m, k, stream)

        w_buf = _SCRATCH.get_w(rows, k, x.device)
        lib.launch_h4_decode_from_tiled_fp16(
            self.h4_qt.data_ptr(), self.h4_s.data_ptr(), w_buf.data_ptr(), rows, k, stream
        )

        y = F.linear(x_rot, w_buf, None)
        if dyn_scale is not None:
            y = y.to(orig_dtype) * dyn_scale.to(orig_dtype)
        elif orig_dtype != torch.float16:
            y = y.to(orig_dtype)

        if self.bias is not None:
            y = y + self.bias.to(y.dtype)

        return y.reshape(*orig_shape[:-1], rows)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, bits=4.125"


class WarpBitT25DiTLinear(nn.Module):
    """2.625-bit WarpBit-T2.5 (Block-128 FWHT + 256-State Irwin-Hall Bitshift Trellis) drop-in Linear for DiTs."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if out_features % 16 != 0 or in_features % 256 != 0:
            raise ValueError(f"WarpBitT25DiTLinear requires rows%16==0 and k%256==0, got {(out_features, in_features)}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "t25_u4",
            torch.empty((out_features // 16, in_features // 256, 2, 32, 4), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "t25_u1",
            torch.empty((out_features // 16, in_features // 256, 2, 32), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "t25_s",
            torch.empty((out_features, in_features // 128), dtype=torch.float16, device=device),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16, device=device))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        k = self.in_features
        rows = self.out_features
        m = x.numel() // k
        x_2d = x.reshape(m, k)

        x_f16, dyn_scale = _prep_fp16_with_guard(x_2d)
        lib_h4 = get_h4_lib()
        lib_t25 = get_t25_lib()
        stream = torch.cuda.current_stream(x.device).cuda_stream

        x_rot = _SCRATCH.get_x(m, k, x.device)
        lib_h4.launch_h4_fwht128_fp16(x_f16.data_ptr(), x_rot.data_ptr(), m, k, stream)

        w_buf = _SCRATCH.get_w(rows, k, x.device)
        lib_t25.launch_t2p5_decode_rows_fp16(
            self.t25_u4.data_ptr(),
            self.t25_u1.data_ptr(),
            self.t25_s.data_ptr(),
            w_buf.data_ptr(),
            0,
            rows,
            k,
            stream,
        )

        y = F.linear(x_rot, w_buf, None)
        if dyn_scale is not None:
            y = y.to(orig_dtype) * dyn_scale.to(orig_dtype)
        elif orig_dtype != torch.float16:
            y = y.to(orig_dtype)

        if self.bias is not None:
            y = y + self.bias.to(y.dtype)

        return y.reshape(*orig_shape[:-1], rows)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, bits=2.625"
