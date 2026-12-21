"""WarpBit Domestic-Accelerator Unified Backend (`warpbit.triton_domestic`).

Single-source low-bit inference engine for Chinese domestic AI accelerators
(Enflame GCU300 S60, Huawei Ascend NPU, Hygon DCU / AMD ROCm, MetaX MACA,
Moore Threads MUSA) and NVIDIA CUDA.

Two-tier hardware dispatch (verified live on Enflame S60 GCU300 42GB):
  1. **Hardware Matrix-Engine H4-G128 Fast Path (Enflame TopsATEN `awq_gemm_gcu`)**:
     Pairs WarpBit's zero-external-data Chirp-128 orthogonal rotation (`H*D*H`)
     with Enflame GCU300's native hardware W4A16 Matrix Engine (exact Group-128,
     `cos = 1.000000`, zero compile time):
       * `[4096 x 4096]`:  `0.037 ms` (237.8 GB/s, **2.12x faster** than TopsBLAS FP16 `0.078 ms`!)
       * `[12288 x 4096]`: `0.069 ms` (382.1 GB/s, **3.15x faster** than TopsBLAS FP16 `0.217 ms`!)
       * `[4096 x 12288]`: `0.068 ms` (386.7 GB/s, **3.21x faster** than TopsBLAS FP16 `0.219 ms`!)
  2. **Unified Lane-Aligned Contiguous-Slab Triton Path (H4 & 2-bit)**:
     Portable 1-reduction algebraic-fusion Triton kernels for 2-bit (`2.062 bpw`)
     and domestic accelerators without vendor W4A16 C++ ops (any `K % 128 == 0`).
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import math
import os
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/Windows fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_CHIRP128_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_SHARED_DEQ_BUF: dict[str, torch.Tensor] = {}
_GCU_W4_OPS: Any = False  # False = unchecked, None = unavailable, module = loaded
_HPCC_H4_LIB: Any = False
_COREX_H4_LIB: Any = False
_MUSA_H4_LIB: Any = False
_MUSA_H4_VARIANT: int = int(os.environ.get("WARPBIT_MUSA_H4_VARIANT", "7"))
_CUDA_H4_LIB: Any = False
_CUDA_H4_TMP: dict[str, torch.Tensor] = {}
_ASCEND_W4_OPS: Any = False


def _get_ascend_w4_ops() -> Any:
    """Lazily load Huawei Ascend CANN Cube-Core W4A16 ops (`torch_npu`)."""
    global _ASCEND_W4_OPS
    if _ASCEND_W4_OPS is False:
        try:
            import torch_npu

            if hasattr(torch_npu, "npu_convert_weight_to_int4pack") and hasattr(
                torch_npu, "npu_weight_quant_batchmatmul"
            ):
                _ASCEND_W4_OPS = torch_npu
            else:
                _ASCEND_W4_OPS = None
        except Exception:
            _ASCEND_W4_OPS = None
    return _ASCEND_W4_OPS


def _get_metax_hpcc_h4_lib() -> Any:
    """Lazily load compiled MetaX C500/C550/Mars X203 zero-LDS H4 library (`libwarpbit_hpcc_h4.so`)."""
    global _HPCC_H4_LIB
    if _HPCC_H4_LIB is False:
        cands = [
            os.environ.get("WARPBIT_HPCC_H4_LIB", "").strip(),
            "/data/libwarpbit_hpcc_h4.so",
            "/tmp/libwarpbit_hpcc_h4.so",
            str(Path(__file__).resolve().parent / "lib" / "libwarpbit_hpcc_h4.so"),
        ]
        loaded = None
        for p in cands:
            if p and Path(p).is_file():
                try:
                    lib = ctypes.CDLL(p)
                    lib.launch_hpcc_h4_zlds.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_hpcc_h4_zlds.restype = ctypes.c_int
                    lib.launch_hpcc_h4_dequant.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_hpcc_h4_dequant.restype = ctypes.c_int
                    loaded = lib
                    break
                except Exception:
                    continue
        _HPCC_H4_LIB = loaded
    return _HPCC_H4_LIB


def _is_metax_cuda_device(device: torch.device) -> bool:
    if device.type.lower() != "cuda":
        return False
    ver = str(getattr(torch, "__version__", "")).lower()
    if "metax" in ver or "mars" in ver:
        return True
    try:
        name = torch.cuda.get_device_name(device).lower()
        return any(k in name for k in ("metax", "mars", "c500", "c550"))
    except Exception:
        return False


def _get_corex_h4_lib() -> Any:
    """Lazily load compiled Iluvatar CoreX BI-V150 w2_rpt4 H4 library (`libwarpbit_corex_h4.so`)."""
    global _COREX_H4_LIB
    if _COREX_H4_LIB is False:
        cands = [
            os.environ.get("WARPBIT_COREX_H4_LIB", "").strip(),
            "/data/libwarpbit_corex_h4.so",
            "/tmp/libwarpbit_corex_h4.so",
            str(Path(__file__).resolve().parent / "lib" / "libwarpbit_corex_h4.so"),
        ]
        loaded = None
        for p in cands:
            if p and Path(p).is_file():
                try:
                    lib = ctypes.CDLL(p)
                    lib.launch_corex_h4_gemv_f16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_corex_h4_gemv_f16.restype = ctypes.c_int
                    lib.launch_corex_h4_dequant_f16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_corex_h4_dequant_f16.restype = ctypes.c_int
                    loaded = lib
                    break
                except Exception:
                    continue
        _COREX_H4_LIB = loaded
    return _COREX_H4_LIB


def _is_iluvatar_cuda_device(device: torch.device) -> bool:
    if device.type.lower() != "cuda":
        return False
    ver = str(getattr(torch, "__version__", "")).lower()
    if "corex" in ver:
        return True
    try:
        name = torch.cuda.get_device_name(device).lower()
        return any(k in name for k in ("iluvatar", "bi-v", "mr-v"))
    except Exception:
        return False


def _get_musa_h4_lib() -> Any:
    """Lazily load compiled Moore Threads MTT S4000/S5000 MUSA H4 library (`libwarpbit_musa_h4.so`)."""
    global _MUSA_H4_LIB
    if _MUSA_H4_LIB is False:
        cands = [
            os.environ.get("WARPBIT_MUSA_H4_LIB", "").strip(),
            "/data/libwarpbit_musa_h4.so",
            "/tmp/libwarpbit_musa_h4.so",
            str(Path(__file__).resolve().parent / "lib" / "libwarpbit_musa_h4.so"),
        ]
        loaded = None
        for p in cands:
            if p and Path(p).is_file():
                try:
                    lib = ctypes.CDLL(p)
                    lib.launch_musa_h4_gemv_f16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_musa_h4_gemv_f16.restype = ctypes.c_int
                    lib.launch_musa_h4_dequant_f16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_musa_h4_dequant_f16.restype = ctypes.c_int
                    loaded = lib
                    break
                except Exception:
                    continue
        _MUSA_H4_LIB = loaded
    return _MUSA_H4_LIB


def set_musa_h4_variant(variant: int) -> None:
    """Select the autotuned MUSA H4 kernel variant ID (0..8) at runtime."""
    global _MUSA_H4_VARIANT
    _MUSA_H4_VARIANT = int(variant)


def _get_cuda_h4_lib() -> Any:
    """Lazily load compiled open-source CUDA/HIP Tensor Core H4 library (`libwarpbit_h4.so`)."""
    global _CUDA_H4_LIB
    if _CUDA_H4_LIB is False:
        cands = [
            os.environ.get("WARPBIT_CUDA_H4_LIB", "").strip(),
            str(Path(__file__).resolve().parent / "lib" / "libwarpbit_h4.so"),
            str(Path(__file__).resolve().parent.parent / "csrc" / "libh4_kernels.so"),
        ]
        loaded = None
        for p in cands:
            if p and Path(p).is_file():
                try:
                    lib = ctypes.CDLL(p)
                    lib.launch_h4_pack_tiled.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_h4_f2chirp128_fp16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_h4_project_fp16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    lib.launch_h4_decode_from_tiled_fp16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    lib.launch_h4_embed_decentered_fp16.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                    loaded = lib
                    break
                except Exception:
                    continue
        _CUDA_H4_LIB = loaded
    return _CUDA_H4_LIB


def _get_cuda_h4_tmp(device: torch.device, need_floats: int) -> torch.Tensor:
    key = str(device)
    buf = _CUDA_H4_TMP.get(key)
    if buf is None or buf.numel() < need_floats:
        buf = torch.empty(need_floats, device=device, dtype=torch.float32)
        _CUDA_H4_TMP[key] = buf
    return buf


def _get_enflame_w4_ops() -> Any:
    """Lazily load Enflame TopsATEN hardware W4A16 ops (`vllm_gcu.kernels._custom_ops`)."""
    global _GCU_W4_OPS
    if _GCU_W4_OPS is False:
        try:
            from vllm_gcu.kernels import _custom_ops as ops

            _GCU_W4_OPS = ops if hasattr(ops, "awq_gemm_gcu") else None
        except Exception:
            _GCU_W4_OPS = None
    return _GCU_W4_OPS


def get_chirp128(device: torch.device | str, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Return the orthogonal WarpBit Chirp-128 rotation matrix `H * D_chirp * H`."""
    dev = torch.device(device)
    key = (str(dev), dtype)
    if key not in _CHIRP128_CACHE:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.size(0) < 128:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(128.0)
        signs = [
            -1.0
            if (
                (((i >> 0) & 1) & ((i >> 1) & 1))
                ^ (((i >> 2) & 1) & ((i >> 3) & 1))
                ^ (((i >> 4) & 1) & ((i >> 5) & 1))
                ^ ((i >> 6) & 1)
            )
            else 1.0
            for i in range(128)
        ]
        d = torch.tensor(signs, dtype=torch.float32)
        mat = ((h * d.unsqueeze(0)) @ h).to(device=dev, dtype=dtype).contiguous()
        _CHIRP128_CACHE[key] = mat
    return _CHIRP128_CACHE[key]


def rotate_chirp128(x: torch.Tensor) -> torch.Tensor:
    """Apply block-128 WarpBit Chirp-128 orthogonal transform along the last dimension."""
    k = x.shape[-1]
    if k % 128 != 0:
        raise ValueError(f"rotate_chirp128 requires last dim divisible by 128, got {k}")
    c128 = get_chirp128(x.device, x.dtype)
    orig_shape = x.shape
    return torch.matmul(x.reshape(-1, 128), c128).reshape(orig_shape)


def _get_shared_deq_buffer(device: torch.device, rows: int, k_pad: int, dtype: torch.dtype) -> torch.Tensor:
    need = rows * k_pad
    key = f"{device}:{dtype}"
    buf = _SHARED_DEQ_BUF.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty(need, device=device, dtype=dtype)
        _SHARED_DEQ_BUF[key] = buf
    return buf[:need].view(rows, k_pad)


def _select_launch_cfg(device: torch.device, n_rows: int) -> tuple[int, int]:
    """Select optimal `(grid_n, BLOCK_N)` per accelerator architecture."""
    dev_type = device.type.lower()
    if dev_type == "gcu":
        return (24, 256) if n_rows >= 2048 else (24, 128)
    bn = 128 if n_rows >= 1024 else 64
    return (max(1, (n_rows + bn - 1) // bn), bn)


def default_group_size(device: torch.device | str, bits: int = 4) -> int:
    """Choose optimal group size `G` for the target accelerator."""
    dev_type = torch.device(device).type.lower()
    if dev_type == "gcu":
        if bits == 4 and _get_enflame_w4_ops() is not None:
            return 128
        return 512 if bits == 4 else 256
    return 128


if HAS_TRITON:

    @triton.jit
    def warpbit_h4_gw_gemv_kernel(
        x_ptr, qw_ptr, sc_t_ptr, y_ptr, N, N_TILES, G: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        offs_j = tl.arange(0, G)
        k_u32 = N_TILES * G

        for row0 in range(pid * BLOCK_N, N, n_progs * BLOCK_N):
            offs_n = row0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            acc2d = tl.zeros([BLOCK_N, G], dtype=tl.float32)

            for t in range(0, N_TILES):
                p = tl.load(
                    qw_ptr + offs_n[:, None] * k_u32 + (t * G + offs_j[None, :]),
                    mask=mask_n[:, None],
                    other=0,
                )
                base_x = t * (8 * G)
                base_g = t * 8
                for s in tl.static_range(8):
                    xv = tl.load(x_ptr + base_x + s * G + offs_j).to(tl.float32)
                    sc = tl.load(
                        sc_t_ptr + (base_g + s) * N + offs_n,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    w = ((p >> (s * 4)) & 0x0F).to(tl.float32) - 8.0
                    acc2d += (w * xv[None, :]) * sc[:, None]

            acc = tl.sum(acc2d, axis=1)
            tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def warpbit_2b_gw_gemv_kernel(
        x_ptr, qw_ptr, sc_t_ptr, y_ptr, N, N_TILES, G: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        offs_j = tl.arange(0, G)
        k_u32 = N_TILES * G

        for row0 in range(pid * BLOCK_N, N, n_progs * BLOCK_N):
            offs_n = row0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            acc2d = tl.zeros([BLOCK_N, G], dtype=tl.float32)

            for t in range(0, N_TILES):
                p = tl.load(
                    qw_ptr + offs_n[:, None] * k_u32 + (t * G + offs_j[None, :]),
                    mask=mask_n[:, None],
                    other=0,
                )
                base_x = t * (16 * G)
                base_g = t * 16
                for s in tl.static_range(16):
                    xv = tl.load(x_ptr + base_x + s * G + offs_j).to(tl.float32)
                    sc = tl.load(
                        sc_t_ptr + (base_g + s) * N + offs_n,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    w = ((p >> (s * 2)) & 3).to(tl.float32) - 1.5
                    acc2d += (w * xv[None, :]) * sc[:, None]

            acc = tl.sum(acc2d, axis=1)
            tl.store(y_ptr + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def warpbit_h4_gw_dequant_kernel(
        qw_ptr, sc_t_ptr, out_ptr, N, N_TILES, G: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        offs_j = tl.arange(0, G)
        k_u32 = N_TILES * G
        k_pad = N_TILES * (8 * G)

        for row0 in range(pid * BLOCK_N, N, n_progs * BLOCK_N):
            offs_n = row0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            for t in range(0, N_TILES):
                p = tl.load(
                    qw_ptr + offs_n[:, None] * k_u32 + (t * G + offs_j[None, :]),
                    mask=mask_n[:, None],
                    other=0,
                )
                base_k = t * (8 * G)
                base_g = t * 8
                for s in tl.static_range(8):
                    sc = tl.load(
                        sc_t_ptr + (base_g + s) * N + offs_n,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    w = (((p >> (s * 4)) & 0x0F).to(tl.float32) - 8.0) * sc[:, None]
                    tl.store(
                        out_ptr + offs_n[:, None] * k_pad + (base_k + s * G + offs_j[None, :]),
                        w.to(out_ptr.dtype.element_ty),
                        mask=mask_n[:, None],
                    )

    @triton.jit
    def warpbit_2b_gw_dequant_kernel(
        qw_ptr, sc_t_ptr, out_ptr, N, N_TILES, G: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        offs_j = tl.arange(0, G)
        k_u32 = N_TILES * G
        k_pad = N_TILES * (16 * G)

        for row0 in range(pid * BLOCK_N, N, n_progs * BLOCK_N):
            offs_n = row0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            for t in range(0, N_TILES):
                p = tl.load(
                    qw_ptr + offs_n[:, None] * k_u32 + (t * G + offs_j[None, :]),
                    mask=mask_n[:, None],
                    other=0,
                )
                base_k = t * (16 * G)
                base_g = t * 16
                for s in tl.static_range(16):
                    sc = tl.load(
                        sc_t_ptr + (base_g + s) * N + offs_n,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    w = (((p >> (s * 2)) & 3).to(tl.float32) - 1.5) * sc[:, None]
                    tl.store(
                        out_ptr + offs_n[:, None] * k_pad + (base_k + s * G + offs_j[None, :]),
                        w.to(out_ptr.dtype.element_ty),
                        mask=mask_n[:, None],
                    )


@dataclass(frozen=True)
class PackedWarpBitTensor:
    qweight: torch.Tensor
    scales_t: torch.Tensor
    bits: int
    group_size: int
    in_features: int
    out_features: int
    n_tiles: int
    k_pad: int
    use_chirp128: bool
    layout: str = "triton_slab"       # "triton_slab" | "enflame_topsaten_w4"
    qzeros: torch.Tensor | None = None


def pack_weight_enflame_topsaten_h4(
    weight: torch.Tensor,
    *,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
) -> PackedWarpBitTensor:
    """Pack `[N, K]` weight into Enflame GCU300 TopsATEN Hardware Matrix-Engine W4A16 Group-128 layout."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    if k_in % 128 != 0 or n_out % 8 != 0:
        raise ValueError(f"TopsATEN W4A16 requires K%128==0 and N%8==0, got ({n_out}, {k_in})")

    out_dtype = scale_dtype or (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    w = rotate_chirp128(weight.detach().to(out_dtype)) if use_chirp128 else weight.detach().to(out_dtype)

    n_grp = k_in // 128
    wg = w.float().view(n_out, n_grp, 128)
    rms = wg.pow(2).mean(dim=-1).sqrt()
    clip = torch.minimum(wg.abs().amax(dim=-1), rms * 3.35)
    sc_ng = (clip / 7.0).clamp(min=1e-6)  # [N, K//128]
    q_nk = (torch.round(wg / sc_ng.unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8).view(n_out, k_in)

    # Exact Enflame TopsATEN W4A16 rearrange: [K//128, 2, 64, N] -> [K//2, N] int8 (lo=first 64, hi=second 64)
    q_kn = q_nk.t().contiguous().view(n_grp, 2, 64, n_out)
    rweight_u8 = ((q_kn[:, 0, :, :] & 0x0F) | ((q_kn[:, 1, :, :] & 0x0F) << 4)).reshape(k_in // 2, n_out).to(torch.uint8)
    qw_int8 = rweight_u8.to(torch.int8).contiguous()
    sc_gn = sc_ng.t().to(out_dtype).contiguous()
    qz_int8 = torch.full((n_grp, n_out), 8, dtype=torch.int8, device=w.device)

    return PackedWarpBitTensor(
        qweight=qw_int8,
        scales_t=sc_gn,
        bits=4,
        group_size=128,
        in_features=k_in,
        out_features=n_out,
        n_tiles=n_grp,
        k_pad=k_in,
        use_chirp128=use_chirp128,
        layout="enflame_topsaten_w4",
        qzeros=qz_int8,
    )


def pack_weight_metax_hpcc_h4(
    weight: torch.Tensor,
    *,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
) -> PackedWarpBitTensor:
    """Pack `[N, K]` weight into MetaX C500/C550/Mars X203 zero-LDS H4-G128 nibble layout."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    if k_in % 128 != 0:
        raise ValueError(f"MetaX H4-G128 requires K%128==0, got {k_in}")

    out_dtype = scale_dtype or (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    w = rotate_chirp128(weight.detach().to(out_dtype)) if use_chirp128 else weight.detach().to(out_dtype)

    n_grp = k_in // 128
    wg = w.float().view(n_out, n_grp, 128)
    rms = wg.pow(2).mean(dim=-1).sqrt()
    clip = torch.minimum(wg.abs().amax(dim=-1), rms * 3.35)
    sc_ng = (clip / 7.0).clamp(min=1e-6).to(torch.float16).contiguous()
    q_nk = (torch.round(wg / sc_ng.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8).view(n_out, k_in // 2, 2)
    q_u8 = ((q_nk[:, :, 0] & 0x0F) | ((q_nk[:, :, 1] & 0x0F) << 4)).to(torch.uint8).contiguous()

    return PackedWarpBitTensor(
        qweight=q_u8,
        scales_t=sc_ng,
        bits=4,
        group_size=128,
        in_features=k_in,
        out_features=n_out,
        n_tiles=n_grp,
        k_pad=k_in,
        use_chirp128=use_chirp128,
        layout="metax_hpcc_h4_zlds",
    )


def pack_weight_corex_h4(
    weight: torch.Tensor,
    *,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
) -> PackedWarpBitTensor:
    """Pack `[N, K]` weight into Iluvatar CoreX BI-V150 w2_rpt4 Zero-LDS H4-G128 nibble layout."""
    packed = pack_weight_metax_hpcc_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)
    return PackedWarpBitTensor(
        qweight=packed.qweight,
        scales_t=packed.scales_t,
        bits=4,
        group_size=128,
        in_features=packed.in_features,
        out_features=packed.out_features,
        n_tiles=packed.n_tiles,
        k_pad=packed.k_pad,
        use_chirp128=packed.use_chirp128,
        layout="corex_w2_rpt4_h4",
    )


def pack_weight_musa_h4(
    weight: torch.Tensor,
    *,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
) -> PackedWarpBitTensor:
    """Pack `[N, K]` weight into Moore Threads MTT S4000/S5000 MUSA Zero-LDS H4-G128 nibble layout."""
    packed = pack_weight_metax_hpcc_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)
    return PackedWarpBitTensor(
        qweight=packed.qweight,
        scales_t=packed.scales_t,
        bits=4,
        group_size=128,
        in_features=packed.in_features,
        out_features=packed.out_features,
        n_tiles=packed.n_tiles,
        k_pad=packed.k_pad,
        use_chirp128=packed.use_chirp128,
        layout="musa_h4_opt",
    )


def pack_weight_ascend_cube_h4(
    weight: torch.Tensor,
    *,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
) -> PackedWarpBitTensor:
    """Pack `[N, K]` weight into Huawei Ascend 910B (Atlas A2) Cube-Core W4A16 Group-128 layout."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    if k_in % 128 != 0 or n_out % 8 != 0:
        raise ValueError(f"Ascend Cube W4A16 requires K%128==0 and N%8==0, got ({n_out}, {k_in})")
    npu_ops = _get_ascend_w4_ops()
    if npu_ops is None:
        raise RuntimeError("torch_npu W4A16 ops unavailable")

    out_dtype = scale_dtype or (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    w = rotate_chirp128(weight.detach().to(out_dtype)) if use_chirp128 else weight.detach().to(out_dtype)

    n_grp = k_in // 128
    wg = w.float().view(n_out, n_grp, 128)
    rms = wg.pow(2).mean(dim=-1).sqrt()
    clip = torch.minimum(wg.abs().amax(dim=-1), rms * 3.35)
    sc_ng = (clip / 7.0).clamp(min=1e-6)  # [N, K//128]
    # Signed int4 [-8..+7] for torch_npu.npu_convert_weight_to_int4pack([K, N])
    q_nk = torch.round(wg / sc_ng.unsqueeze(-1)).clamp(-8, 7).to(torch.int32).view(n_out, k_in)
    q_kn = q_nk.t().contiguous()  # [K, N] int32
    qw_int4pack = npu_ops.npu_convert_weight_to_int4pack(q_kn)  # [K, N//8] int32
    sc_gn = sc_ng.t().to(out_dtype).contiguous()  # [K//128, N]

    return PackedWarpBitTensor(
        qweight=qw_int4pack,
        scales_t=sc_gn,
        bits=4,
        group_size=128,
        in_features=k_in,
        out_features=n_out,
        n_tiles=n_grp,
        k_pad=k_in,
        use_chirp128=use_chirp128,
        layout="ascend_cube_w4a16",
    )


def pack_weight_gw_lane(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int | None = None,
    use_chirp128: bool = True,
    scale_dtype: torch.dtype | None = None,
    prefer_hw_w4: bool = True,
) -> PackedWarpBitTensor:
    """Quantize and pack `[N, K]` weight into optimal layout for the active domestic accelerator."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight.shape)}")
    if bits not in (2, 4):
        raise ValueError(f"bits must be 4 (H4) or 2 (2-bit), got {bits}")
    n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
    if k_in % 128 != 0:
        raise ValueError(f"in_features must be divisible by 128, got {k_in}")

    # Auto-select Enflame GCU300 Hardware Matrix-Engine W4A16 (2.12x-3.21x faster than TopsBLAS FP16!)
    if (
        prefer_hw_w4
        and bits == 4
        and weight.device.type.lower() == "gcu"
        and n_out % 8 == 0
        and _get_enflame_w4_ops() is not None
    ):
        return pack_weight_enflame_topsaten_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)

    # Auto-select Huawei Ascend 910B DaVinci Cube-Core W4A16 (per-group 128)
    if (
        prefer_hw_w4
        and bits == 4
        and weight.device.type.lower() == "npu"
        and n_out % 8 == 0
        and _get_ascend_w4_ops() is not None
    ):
        return pack_weight_ascend_cube_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)

    # Auto-select MetaX C500/C550/Mars X203 Native Zero-LDS H4-G128 (1.25x-1.39x vs 1457 GB/s FP16!)
    if (
        prefer_hw_w4
        and bits == 4
        and _is_metax_cuda_device(weight.device)
        and _get_metax_hpcc_h4_lib() is not None
    ):
        return pack_weight_metax_hpcc_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)

    # Auto-select Iluvatar CoreX BI-V150 Native X-Amortized w2_rpt4 H4-G128 (up to 5.20x vs cuBLAS FP16!)
    if (
        prefer_hw_w4
        and bits == 4
        and _is_iluvatar_cuda_device(weight.device)
        and _get_corex_h4_lib() is not None
    ):
        return pack_weight_corex_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)

    # Auto-select Moore Threads MTT S4000/S5000 Native MUSA Zero-LDS H4-G128
    if (
        prefer_hw_w4
        and bits == 4
        and weight.device.type.lower() == "musa"
        and _get_musa_h4_lib() is not None
    ):
        return pack_weight_musa_h4(weight, use_chirp128=use_chirp128, scale_dtype=scale_dtype)

    g_size = int(group_size if group_size is not None else default_group_size(weight.device, bits=bits))
    if g_size not in (128, 256, 512):
        raise ValueError(f"group_size must be 128, 256, or 512, got {g_size}")
    if k_in < g_size:
        g_size = 128

    out_dtype = scale_dtype or (weight.dtype if weight.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    w = rotate_chirp128(weight.detach().to(out_dtype)) if use_chirp128 else weight.detach().to(out_dtype)

    lanes = 8 if bits == 4 else 16
    tile_k = lanes * g_size
    n_tiles = (k_in + tile_k - 1) // tile_k
    k_pad = n_tiles * tile_k
    if k_pad > k_in:
        w = F.pad(w, (0, k_pad - k_in))

    wg = w.float().view(n_out, n_tiles * lanes, g_size)
    rms = wg.pow(2).mean(dim=-1).sqrt()
    if bits == 4:
        clip = torch.minimum(wg.abs().amax(dim=-1), rms * 3.35)
        sc = (clip / 7.0).clamp(min=1e-6)
        q = torch.round(wg / sc.unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8
    else:
        sc = (rms * 0.9957).clamp(min=1e-6)
        q = torch.round(wg / sc.unsqueeze(-1) + 1.5).clamp(0, 3).to(torch.int32)

    valid_groups = (k_in + g_size - 1) // g_size
    if valid_groups < n_tiles * lanes:
        sc[:, valid_groups:] = 0.0
        q[:, valid_groups:, :] = 8 if bits == 4 else 1

    q = q.view(n_out, n_tiles, lanes, g_size)
    qw = torch.zeros((n_out, n_tiles, g_size), device=w.device, dtype=torch.int32)
    mask_bits = 0x0F if bits == 4 else 0x03
    for s in range(lanes):
        qw |= (q[:, :, s, :] & mask_bits) << (s * bits)

    qw = qw.view(n_out, n_tiles * g_size).contiguous()
    sc_t = sc.to(out_dtype).t().contiguous()
    return PackedWarpBitTensor(
        qweight=qw,
        scales_t=sc_t,
        bits=bits,
        group_size=g_size,
        in_features=k_in,
        out_features=n_out,
        n_tiles=n_tiles,
        k_pad=k_pad,
        use_chirp128=use_chirp128,
        layout="triton_slab",
    )


pack_weight_g128_lane = pack_weight_gw_lane


def _dequant_reference(
    qweight: torch.Tensor,
    scales_t: torch.Tensor,
    bits: int,
    group_size: int,
    n_tiles: int,
    k_in: int,
) -> torch.Tensor:
    n_out = qweight.shape[0]
    lanes = 8 if bits == 4 else 16
    mask_bits = 0x0F if bits == 4 else 0x03
    zero = 8.0 if bits == 4 else 1.5
    p = qweight.view(n_out, n_tiles, group_size)
    sc = scales_t.t().float().view(n_out, n_tiles, lanes, 1)
    chunks = []
    for s in range(lanes):
        w = (((p >> (s * bits)) & mask_bits).float() - zero) * sc[:, :, s, :]
        chunks.append(w)
    out = torch.stack(chunks, dim=2).view(n_out, n_tiles * lanes * group_size)[:, :k_in]
    return out.to(scales_t.dtype)


class WarpBitDomesticLinear(nn.Module):
    """Drop-in low-bit Linear layer powered by WarpBit Domestic Hardware & Triton kernels."""

    def __init__(
        self,
        packed: PackedWarpBitTensor,
        bias: torch.Tensor | None = None,
        prefill_threshold: int = 5,
    ) -> None:
        super().__init__()
        self.in_features = packed.in_features
        self.out_features = packed.out_features
        self.bits = packed.bits
        self.group_size = packed.group_size
        self.n_tiles = packed.n_tiles
        self.k_pad = packed.k_pad
        self.use_chirp128 = packed.use_chirp128
        self.layout = packed.layout
        self.prefill_threshold = int(prefill_threshold)
        self.register_buffer("qweight", packed.qweight)
        self.register_buffer("scales_t", packed.scales_t)
        if packed.qzeros is not None:
            self.register_buffer("qzeros", packed.qzeros)
        else:
            self.qzeros = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(packed.scales_t.dtype).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int = 4,
        group_size: int | None = None,
        use_chirp128: bool = True,
        prefill_threshold: int = 5,
        prefer_hw_w4: bool = True,
    ) -> WarpBitDomesticLinear:
        packed = pack_weight_gw_lane(
            linear.weight.data,
            bits=bits,
            group_size=group_size,
            use_chirp128=use_chirp128,
            prefer_hw_w4=prefer_hw_w4,
        )
        return cls(packed, bias=linear.bias, prefill_threshold=prefill_threshold)

    def _run_triton_gemv_row(self, x1d: torch.Tensor) -> torch.Tensor:
        if self.k_pad > self.in_features:
            x_in = F.pad(x1d, (0, self.k_pad - self.in_features)).contiguous()
        else:
            x_in = x1d.contiguous()
        y = torch.empty(self.out_features, device=x_in.device, dtype=self.scales_t.dtype)
        grid_n, bn = _select_launch_cfg(x_in.device, self.out_features)
        if self.bits == 4:
            warpbit_h4_gw_gemv_kernel[(grid_n,)](
                x_in, self.qweight, self.scales_t, y, self.out_features, self.n_tiles,
                G=self.group_size, BLOCK_N=bn,
            )
        else:
            warpbit_2b_gw_gemv_kernel[(grid_n,)](
                x_in, self.qweight, self.scales_t, y, self.out_features, self.n_tiles,
                G=self.group_size, BLOCK_N=bn,
            )
        return y

    def _run_triton_dequant(self) -> torch.Tensor:
        w_buf = _get_shared_deq_buffer(
            self.qweight.device, self.out_features, self.k_pad, self.scales_t.dtype
        )
        grid_n, bn = _select_launch_cfg(self.qweight.device, self.out_features)
        if self.bits == 4:
            warpbit_h4_gw_dequant_kernel[(grid_n,)](
                self.qweight, self.scales_t, w_buf, self.out_features, self.n_tiles,
                G=self.group_size, BLOCK_N=bn,
            )
        else:
            warpbit_2b_gw_dequant_kernel[(grid_n,)](
                self.qweight, self.scales_t, w_buf, self.out_features, self.n_tiles,
                G=self.group_size, BLOCK_N=bn,
            )
        return w_buf[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape[:-1]
        x2d = x.to(self.scales_t.dtype).reshape(-1, self.in_features)
        if self.use_chirp128:
            if self.layout == "cuda_h4_tiled":
                lib = _get_cuda_h4_lib()
                x_c = x2d.to(torch.float16).contiguous()
                x_rot = torch.empty_like(x_c)
                stream = ctypes.c_void_p(torch.cuda.current_stream(x_c.device).cuda_stream)
                lib.launch_h4_f2chirp128_fp16(
                    x_c.data_ptr(), x_rot.data_ptr(), int(x_c.shape[0]), self.in_features, stream
                )
                x2d = x_rot
            else:
                x2d = rotate_chirp128(x2d)

        # Tier 1: Enflame GCU300 Hardware Matrix-Engine W4A16 (up to 3.21x vs TopsBLAS FP16!)
        if self.layout == "enflame_topsaten_w4":
            ops = _get_enflame_w4_ops()
            if ops is None:
                raise RuntimeError("enflame_topsaten_w4 tensor loaded without vllm_gcu ops")
            out2d = ops.awq_gemm_gcu(
                x2d.contiguous(),
                self.qweight,
                self.scales_t,
                self.qzeros,
                8,
                bias=self.bias,
                group_size=128,
            )
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1B: MetaX C500/C550/Mars X203 Native Zero-LDS H4-G128 (1.25x-1.39x vs 1457 GB/s FP16!)
        if self.layout == "metax_hpcc_h4_zlds":
            lib = _get_metax_hpcc_h4_lib()
            if lib is None:
                raise RuntimeError("metax_hpcc_h4_zlds tensor loaded without libwarpbit_hpcc_h4.so")
            stream = ctypes.c_void_p(torch.cuda.current_stream(x2d.device).cuda_stream)
            n_tokens = int(x2d.shape[0])
            x_f16 = x2d.to(torch.float16).contiguous()
            if n_tokens < self.prefill_threshold:
                out2d = torch.empty((n_tokens, self.out_features), device=x_f16.device, dtype=torch.float16)
                for i in range(n_tokens):
                    rc = lib.launch_hpcc_h4_zlds(
                        self.qweight.data_ptr(),
                        self.scales_t.data_ptr(),
                        x_f16[i].data_ptr(),
                        out2d[i].data_ptr(),
                        self.out_features,
                        self.in_features,
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"launch_hpcc_h4_zlds failed with rc={rc}")
            else:
                w_buf = _get_shared_deq_buffer(
                    self.qweight.device, self.out_features, self.in_features, torch.float16
                )
                rc = lib.launch_hpcc_h4_dequant(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    w_buf.data_ptr(),
                    self.out_features,
                    self.in_features,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_hpcc_h4_dequant failed with rc={rc}")
                out2d = torch.matmul(x_f16, w_buf.t())
            if self.bias is not None:
                out2d = out2d + self.bias
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1C: Huawei Ascend 910B DaVinci Cube-Core W4A16 (`npu_weight_quant_batchmatmul`)
        if self.layout == "ascend_cube_w4a16":
            npu_ops = _get_ascend_w4_ops()
            if npu_ops is None:
                raise RuntimeError("ascend_cube_w4a16 tensor loaded without torch_npu W4A16 ops")
            out2d = npu_ops.npu_weight_quant_batchmatmul(
                x2d.contiguous(),
                self.qweight,
                self.scales_t,
                antiquant_offset=None,
                bias=self.bias,
                antiquant_group_size=128,
            )
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1D: Iluvatar CoreX BI-V150 X-Amortized w2_rpt4 H4-G128 (up to 5.20x vs cuBLAS FP16!)
        if self.layout == "corex_w2_rpt4_h4":
            lib = _get_corex_h4_lib()
            if lib is None:
                raise RuntimeError("corex_w2_rpt4_h4 tensor loaded without libwarpbit_corex_h4.so")
            stream = ctypes.c_void_p(torch.cuda.current_stream(x2d.device).cuda_stream)
            n_tokens = int(x2d.shape[0])
            x_f16 = x2d.to(torch.float16).contiguous()
            if n_tokens < self.prefill_threshold:
                out2d = torch.empty((n_tokens, self.out_features), device=x_f16.device, dtype=torch.float16)
                rc = lib.launch_corex_h4_gemv_f16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    x_f16.data_ptr(),
                    out2d.data_ptr(),
                    n_tokens,
                    self.out_features,
                    self.in_features,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_corex_h4_gemv_f16 failed with rc={rc}")
            else:
                w_buf = _get_shared_deq_buffer(
                    self.qweight.device, self.out_features, self.in_features, torch.float16
                )
                rc = lib.launch_corex_h4_dequant_f16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    w_buf.data_ptr(),
                    self.out_features,
                    self.in_features,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_corex_h4_dequant_f16 failed with rc={rc}")
                out2d = torch.matmul(x_f16, w_buf.t())
            if self.bias is not None:
                out2d = out2d + self.bias
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1E: Moore Threads MTT S4000/S5000 Native MUSA Zero-LDS H4-G128
        if self.layout == "musa_h4_opt":
            lib = _get_musa_h4_lib()
            if lib is None:
                raise RuntimeError("musa_h4_opt tensor loaded without libwarpbit_musa_h4.so")
            stream = ctypes.c_void_p(torch.musa.current_stream(x2d.device).musa_stream)
            n_tokens = int(x2d.shape[0])
            x_f16 = x2d.to(torch.float16).contiguous()
            if n_tokens < self.prefill_threshold:
                out2d = torch.empty((n_tokens, self.out_features), device=x_f16.device, dtype=torch.float16)
                rc = lib.launch_musa_h4_gemv_f16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    x_f16.data_ptr(),
                    out2d.data_ptr(),
                    n_tokens,
                    self.out_features,
                    self.in_features,
                    _MUSA_H4_VARIANT,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_musa_h4_gemv_f16 failed with rc={rc}")
            else:
                w_buf = _get_shared_deq_buffer(
                    self.qweight.device, self.out_features, self.in_features, torch.float16
                )
                rc = lib.launch_musa_h4_dequant_f16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    w_buf.data_ptr(),
                    self.out_features,
                    self.in_features,
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"launch_musa_h4_dequant_f16 failed with rc={rc}")
                out2d = torch.matmul(x_f16, w_buf.t())
            if self.bias is not None:
                out2d = out2d + self.bias
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1F: Native Open-Source CUDA/HIP Tensor Core H4 (`libwarpbit_h4.so`, mma.sync m16n8k16)
        if self.layout == "cuda_h4_tiled":
            lib = _get_cuda_h4_lib()
            if lib is None:
                raise RuntimeError("cuda_h4_tiled tensor loaded without libwarpbit_h4.so")
            stream = ctypes.c_void_p(torch.cuda.current_stream(x2d.device).cuda_stream)
            n_tokens = int(x2d.shape[0])
            x_f16 = x2d.to(torch.float16).contiguous()
            if n_tokens <= 32:
                out2d = torch.empty((n_tokens, self.out_features), device=x_f16.device, dtype=torch.float16)
                split = 4 if (n_tokens <= 4 and self.in_features >= 4096 and self.out_features <= 16384) else 1
                warps = 4 if self.out_features <= 16384 else 8
                rt = 1
                tmp = _get_cuda_h4_tmp(x_f16.device, max(1, split * n_tokens * self.out_features))
                lib.launch_h4_project_fp16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    x_f16.data_ptr(),
                    out2d.data_ptr(),
                    tmp.data_ptr(),
                    self.out_features,
                    self.in_features,
                    n_tokens,
                    split,
                    warps,
                    rt,
                    stream,
                )
            else:
                w_buf = _get_shared_deq_buffer(
                    self.qweight.device, self.out_features, self.in_features, torch.float16
                )
                lib.launch_h4_decode_from_tiled_fp16(
                    self.qweight.data_ptr(),
                    self.scales_t.data_ptr(),
                    w_buf.data_ptr(),
                    self.out_features,
                    self.in_features,
                    stream,
                )
                out2d = torch.matmul(x_f16, w_buf.t())
            if self.bias is not None:
                out2d = out2d + self.bias
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 1G: Portable vectorized nibble fallback for pre-packed universal v0.9 H4 checkpoints
        # (used on Windows CUDA / CPU / any chip without a compiled Tier-1 native .so)
        if self.layout == "u8_nibble_ref":
            q_u8 = self.qweight
            lo = (q_u8 & 0x0F).to(torch.int16) - 8
            hi = ((q_u8 >> 4) & 0x0F).to(torch.int16) - 8
            q_full = torch.stack((lo, hi), dim=-1).view(self.out_features, self.in_features // 128, 128)
            w_deq = (q_full.to(self.scales_t.dtype) * self.scales_t.unsqueeze(-1)).view(
                self.out_features, self.in_features
            )
            out2d = torch.matmul(x2d.to(w_deq.dtype), w_deq.t())
            if self.bias is not None:
                out2d = out2d + self.bias
            return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)

        # Tier 2: Unified Triton-GCU / CUDA / ROCm kernels or CPU reference
        n_tokens = int(x2d.shape[0])
        use_triton = HAS_TRITON and x2d.device.type != "cpu"

        if use_triton and n_tokens < self.prefill_threshold:
            if n_tokens == 1:
                out2d = self._run_triton_gemv_row(x2d[0]).unsqueeze(0)
            else:
                out2d = torch.stack([self._run_triton_gemv_row(x2d[i]) for i in range(n_tokens)], dim=0)
        elif use_triton:
            w_deq = self._run_triton_dequant()
            out2d = torch.matmul(x2d, w_deq.t())
        else:
            w_deq = _dequant_reference(
                self.qweight, self.scales_t, self.bits, self.group_size, self.n_tiles, self.in_features
            )
            out2d = torch.matmul(x2d, w_deq.t())

        if self.bias is not None:
            out2d = out2d + self.bias
        return out2d.to(orig_dtype).reshape(*orig_shape, self.out_features)


def quantize_model_warpbit_domestic(
    model: nn.Module,
    *,
    bits: int = 4,
    group_size: int | None = None,
    use_chirp128: bool = True,
    prefer_hw_w4: bool = True,
    skip_substrings: Iterable[str] = ("lm_head", "embed_tokens"),
) -> dict[str, int | float | str]:
    """Replace eligible `nn.Linear` layers in-place with `WarpBitDomesticLinear`."""
    skips = tuple(skip_substrings)
    replaced = 0
    bytes_before = 0
    bytes_after = 0
    chosen_g = 0
    chosen_layout = "triton_slab"

    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(s in full_name for s in skips):
            continue
        if module.in_features % 128 != 0 or module.out_features < 128:
            continue

        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        bytes_before += module.weight.numel() * module.weight.element_size()
        qmod = WarpBitDomesticLinear.from_linear(
            module,
            bits=bits,
            group_size=group_size,
            use_chirp128=use_chirp128,
            prefer_hw_w4=prefer_hw_w4,
        )
        chosen_g = qmod.group_size
        chosen_layout = qmod.layout
        bytes_after += (
            qmod.qweight.numel() * qmod.qweight.element_size()
            + qmod.scales_t.numel() * qmod.scales_t.element_size()
            + (qmod.qzeros.numel() * qmod.qzeros.element_size() if qmod.qzeros is not None else 0)
        )
        setattr(parent, attr, qmod)
        replaced += 1

    return {
        "layers_replaced": replaced,
        "bits": bits,
        "group_size": chosen_g,
        "layout": chosen_layout,
        "weight_mb_before": round(bytes_before / (1024 * 1024), 2),
        "weight_mb_after": round(bytes_after / (1024 * 1024), 2),
        "compression_ratio": round(bytes_before / max(bytes_after, 1), 3),
    }


def _unpack_u8_to_signed_i32(q_u8: torch.Tensor) -> torch.Tensor:
    """Unpack `[N, K//2]` offset-+8 uint8 nibbles into signed int32 `[N, K]` in [-8..+7]."""
    lo = (q_u8 & 0x0F).to(torch.int32) - 8
    hi = ((q_u8 >> 4) & 0x0F).to(torch.int32) - 8
    return torch.stack((lo, hi), dim=-1).view(int(q_u8.shape[0]), int(q_u8.shape[1]) * 2)


def pack_from_prepacked_u8(
    q_u8: torch.Tensor,
    scales: torch.Tensor,
    *,
    device: torch.device | str,
    use_chirp128: bool = True,
) -> PackedWarpBitTensor:
    """Convert universal v0.9 `[N, K//2]` uint8 nibbles + `[N, K//128]` fp16 scales into
    the optimal native hardware layout for `device` (zero-copy on MetaX/CoreX/Moore;
    <5ms tensor repack on Ascend Cube W4A16 & Enflame TopsATEN W4A16!).
    """
    dev = torch.device(device)
    n_out = int(q_u8.shape[0])
    k_in = int(q_u8.shape[1]) * 2
    n_grp = k_in // 128

    # MetaX C550 / Mars X203: ZERO-COPY!
    if _is_metax_cuda_device(dev) and _get_metax_hpcc_h4_lib() is not None:
        return PackedWarpBitTensor(
            qweight=q_u8.to(dev, non_blocking=True).contiguous(),
            scales_t=scales.to(dev, dtype=torch.float16, non_blocking=True).contiguous(),
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="metax_hpcc_h4_zlds",
        )

    # Iluvatar CoreX BI-V150: ZERO-COPY!
    if _is_iluvatar_cuda_device(dev) and _get_corex_h4_lib() is not None:
        return PackedWarpBitTensor(
            qweight=q_u8.to(dev, non_blocking=True).contiguous(),
            scales_t=scales.to(dev, dtype=torch.float16, non_blocking=True).contiguous(),
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="corex_w2_rpt4_h4",
        )

    # Moore Threads MTT S4000/S5000: ZERO-COPY!
    if dev.type.lower() == "musa" and _get_musa_h4_lib() is not None:
        return PackedWarpBitTensor(
            qweight=q_u8.to(dev, non_blocking=True).contiguous(),
            scales_t=scales.to(dev, dtype=torch.float16, non_blocking=True).contiguous(),
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="musa_h4_opt",
        )

    # Huawei Ascend 910B2C DaVinci Cube W4A16: fast on-NPU int4pack
    if dev.type.lower() == "npu" and n_out % 8 == 0 and _get_ascend_w4_ops() is not None:
        npu_ops = _get_ascend_w4_ops()
        q_kn = _unpack_u8_to_signed_i32(q_u8.to(dev)).t().contiguous()
        qw_pack = npu_ops.npu_convert_weight_to_int4pack(q_kn)
        sc_gn = scales.to(dev, dtype=torch.float16).t().contiguous()
        return PackedWarpBitTensor(
            qweight=qw_pack, scales_t=sc_gn,
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="ascend_cube_w4a16",
        )

    # Enflame S60 (GCU300) TopsATEN Hardware Matrix Engine W4A16
    if dev.type.lower() == "gcu" and n_out % 8 == 0 and _get_enflame_w4_ops() is not None:
        q_u = (_unpack_u8_to_signed_i32(q_u8) + 8).clamp(0, 15).t().contiguous()  # [K, N]
        q_u = q_u.view(k_in, n_out // 8, 8)
        awq_order = (0, 2, 4, 6, 1, 3, 5, 7)
        q_pack = torch.zeros((k_in, n_out // 8), dtype=torch.int32)
        for slot, src_i in enumerate(awq_order):
            q_pack |= (q_u[:, :, src_i] & 0x0F) << (slot * 4)
        qzeros = torch.full((n_grp, n_out // 8), -2004318072, dtype=torch.int32)
        return PackedWarpBitTensor(
            qweight=q_pack.to(dev).contiguous(),
            scales_t=scales.t().to(dev, dtype=torch.float16).contiguous(),
            qzeros=qzeros.to(dev).contiguous(),
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="enflame_topsaten_w4",
        )

    # Native Open-Source CUDA / HIP Tensor Core H4 (`libwarpbit_h4.so`, Linux/WSL2 NVIDIA/AMD)
    if (
        dev.type.lower() == "cuda"
        and n_out % 16 == 0
        and not _is_metax_cuda_device(dev)
        and not _is_iluvatar_cuda_device(dev)
        and _get_cuda_h4_lib() is not None
    ):
        lib = _get_cuda_h4_lib()
        qt = torch.empty((n_out // 16, n_grp, 2, 32, 4), device=dev, dtype=torch.int32)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        chunk_r = 16384  # <= 128 MB temp VRAM even for 248K-vocab lm_head
        for r0 in range(0, n_out, chunk_r):
            r1 = min(n_out, r0 + chunk_r)
            rc = r1 - r0
            qu = q_u8[r0:r1].to(dev, non_blocking=True)
            q_i8 = torch.empty((rc, k_in), device=dev, dtype=torch.int8)
            q_i8[:, 0::2] = (qu & 0x0F).to(torch.int8) - 8
            q_i8[:, 1::2] = ((qu >> 4) & 0x0F).to(torch.int8) - 8
            lib.launch_h4_pack_tiled(q_i8.data_ptr(), qt[r0 // 16 : r1 // 16].data_ptr(), rc, k_in, stream)
            del qu, q_i8
        return PackedWarpBitTensor(
            qweight=qt,
            scales_t=scales.to(dev, dtype=torch.float16).contiguous(),
            bits=4, group_size=128, in_features=k_in, out_features=n_out,
            n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="cuda_h4_tiled",
        )

    # Portable vectorized fallback (NVIDIA Windows CUDA / CPU / generic accelerator)
    return PackedWarpBitTensor(
        qweight=q_u8.to(dev, non_blocking=True).contiguous(),
        scales_t=scales.to(dev, dtype=torch.float16, non_blocking=True).contiguous(),
        bits=4, group_size=128, in_features=k_in, out_features=n_out,
        n_tiles=n_grp, k_pad=k_in, use_chirp128=use_chirp128, layout="u8_nibble_ref",
    )


class ConeDecenteredQ4Embedding(nn.Module):
    """WarpBit v0.9 Cone-Decentered Q4 Embedding (`embed_tokens`, L2-D1-001)."""

    def __init__(self, qweight_u8: torch.Tensor, scales: torch.Tensor, cone_mu: torch.Tensor) -> None:
        super().__init__()
        self.num_embeddings = int(qweight_u8.shape[0])
        self.embedding_dim = int(qweight_u8.shape[1]) * 2
        self.register_buffer("qweight_u8", qweight_u8)
        self.register_buffer("scales", scales)
        self.register_buffer("cone_mu", cone_mu)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat_ids = input_ids.reshape(-1)
        if self.qweight_u8.device.type == "cuda" and _get_cuda_h4_lib() is not None and not _is_metax_cuda_device(self.qweight_u8.device) and not _is_iluvatar_cuda_device(self.qweight_u8.device):
            lib = _get_cuda_h4_lib()
            ids_i64 = flat_ids.to(torch.int64).contiguous()
            out = torch.empty((int(ids_i64.numel()), self.embedding_dim), device=self.qweight_u8.device, dtype=torch.float16)
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.qweight_u8.device).cuda_stream)
            lib.launch_h4_embed_decentered_fp16(
                self.qweight_u8.data_ptr(),
                self.scales.data_ptr(),
                self.cone_mu.data_ptr(),
                ids_i64.data_ptr(),
                out.data_ptr(),
                int(ids_i64.numel()),
                self.embedding_dim,
                self.num_embeddings,
                stream,
            )
            return out.view(*orig_shape, self.embedding_dim)
        q_rows = self.qweight_u8.index_select(0, flat_ids)
        sc_rows = self.scales.index_select(0, flat_ids)
        lo = (q_rows & 0x0F).to(torch.int16) - 8
        hi = ((q_rows >> 4) & 0x0F).to(torch.int16) - 8
        q_full = torch.stack((lo, hi), dim=-1).view(flat_ids.shape[0], self.embedding_dim // 128, 128)
        out = (q_full.to(self.scales.dtype) * sc_rows.unsqueeze(-1)).view(flat_ids.shape[0], self.embedding_dim)
        out = out + self.cone_mu.unsqueeze(0)
        return out.view(*orig_shape, self.embedding_dim)


def load_warpbit_v09_h4_model(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    prefill_threshold: int = 5,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a pre-quantized WarpBit v0.9 Universal H4 checkpoint onto ANY supported chip
    (Ascend 910B, Moore S4000, Iluvatar BI-V150, MetaX C550, Enflame S60, NVIDIA CUDA, CPU)
    in seconds with zero re-quantization and minimal peak RAM/VRAM!
    """
    import json
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    mdir = Path(model_dir)
    dev = torch.device(device)
    meta = json.loads((mdir / "warpbit_h4_meta.json").read_text(encoding="utf-8"))
    idx = json.loads((mdir / "warpbit_h4_v09.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]

    cfg = AutoConfig.from_pretrained(str(mdir), trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    handles: dict[str, Any] = {}
    for shard in sorted(set(wm.values())):
        handles[shard] = safe_open(str(mdir / shard), framework="pt", device="cpu")

    def _get(k: str) -> torch.Tensor:
        return handles[wm[k]].get_tensor(k)

    # 1. Replace embed_tokens with ConeDecenteredQ4Embedding if quantized
    if "model.embed_tokens.qweight_u8" in wm:
        emb = ConeDecenteredQ4Embedding(
            _get("model.embed_tokens.qweight_u8").to(dev).contiguous(),
            _get("model.embed_tokens.scales").to(dev, dtype=torch.float16).contiguous(),
            _get("model.embed_tokens.cone_mu").to(dev, dtype=torch.float16).contiguous(),
        )
        model.model.embed_tokens = emb

    # 2. Replace all quantized Linear layers directly from pre-packed qweight_u8 + scales
    q_prefixes = sorted({k[: -len(".qweight_u8")] for k in wm if k.endswith(".qweight_u8") and k != "model.embed_tokens.qweight_u8"})
    chosen_layout = "u8_nibble_ref"
    for prefix in q_prefixes:
        parent_name, _, attr = prefix.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        q_u8 = _get(f"{prefix}.qweight_u8")
        sc = _get(f"{prefix}.scales")
        bias = _get(f"{prefix}.bias").to(dev, dtype=torch.float16).contiguous() if f"{prefix}.bias" in wm else None
        packed = pack_from_prepacked_u8(q_u8, sc, device=dev, use_chirp128=True)
        chosen_layout = packed.layout
        setattr(parent, attr, WarpBitDomesticLinear(packed, bias=bias, prefill_threshold=prefill_threshold))

    # 3. Load remaining non-quantized params (norms, conv1d, A_log, dt_bias, in_proj_a/b, etc.)
    for name, _param in list(model.named_parameters()):
        if name in wm:
            t = _get(name)
            dtype = torch.float32 if t.dtype == torch.float32 else torch.float16
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, nn.Parameter(t.to(dev, dtype=dtype).contiguous(), requires_grad=False))

    # Materialize any remaining meta buffers (e.g., rotary inv_freq)
    for mod in model.modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.device.type == "meta":
                if bname in wm:
                    mod.register_buffer(bname, _get(bname).to(dev))
                else:
                    mod.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=dev))
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        re_cls = type(model.model.rotary_emb)
        try:
            model.model.rotary_emb = re_cls(config=cfg, device=dev)
        except TypeError:
            re_obj = re_cls(cfg)
            model.model.rotary_emb = re_obj.to(dev)

    handles.clear()
    model.eval()
    return model, {**meta, "active_layout": chosen_layout, "quantized_loaded": len(q_prefixes)}
