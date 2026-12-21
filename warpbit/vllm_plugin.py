"""Unified vLLM 0.34+ inference plugin for WarpBit H4-G128 (4.125-bit) and T2.5 (2.5-bit Trellis).

Supports automatic checkpoint detection directly from `model_config.model` (self-contained folder)
or via environment variables (`WARPBIT_MODEL_DIR`, `N64_H4_DIR`, `N64_T2P5_DIR`).
Falls back cleanly to standard vLLM model loading for non-WarpBit checkpoints.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from warpbit.kernels import get_f2_256s_lib, get_h4_lib, get_t25_1024s_lib, get_t25_lib, get_v08_lib, get_zc_lib

_PATCHED = False
_TMP_BUF_H4 = None
_PREFILL_BUF_H4 = None
_TMP_BUF_T25 = None
_PREFILL_BUF_T25 = None
_CHIRP128_F16: dict[torch.device, torch.Tensor] = {}
_SHARED_EMBED_METHOD = None
_SHARED_LMHEAD_BUFFERS = None  # (h4_qt, h4_s, rows, k)


def _get_chirp128_f16(device: torch.device) -> torch.Tensor:
    if device not in _CHIRP128_F16:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.size(0) < 128:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / (128.0 ** 0.5)
        signs = [
            -1.0 if ((((i >> 0) & 1) & ((i >> 1) & 1)) ^ (((i >> 2) & 1) & ((i >> 3) & 1)) ^ (((i >> 4) & 1) & ((i >> 5) & 1)) ^ ((i >> 6) & 1)) else 1.0
            for i in range(128)
        ]
        d = torch.tensor(signs, device=device, dtype=torch.float32)
        _CHIRP128_F16[device] = ((H * d.unsqueeze(0)) @ H).to(torch.float16).contiguous()
    return _CHIRP128_F16[device]


def detect_checkpoint_format(model_dir: str | Path) -> str | None:
    """Return 'h4', 't25', 't25_1024s', 'v6_f2', or None for a local checkpoint directory."""
    p = Path(model_dir)
    if not p.is_dir():
        return None
    if (p / "warpbit_v6_meta.json").exists() and (
        (p / "layers" / "layer_00.safetensors").exists()
        or (p / "layers" / "layer_000.safetensors").exists()
    ):
        try:
            meta = json.loads((p / "warpbit_v6_meta.json").read_text(encoding="utf-8"))
            if meta.get("format") in ("warpbit_v6_256s_dualpipe", "warpbit_v8_outlier_guard", "warpbit_v8_shortchain16"):
                return "v6_256s"
        except Exception:
            pass
        return "v6_f2"
    if (p / "warpbit_h4_v09.safetensors.index.json").exists():
        return "h4_v09"
    if (p / "h4_part1.safetensors").exists() and (p / "h4_part2.safetensors").exists():
        return "h4"
    if (p / "lm_head_h4.safetensors").exists() and (p / "layers" / "layer_00.safetensors").exists():
        if (p / "warpbit_v02_meta.json").exists():
            return "t25_1024s"
        with safe_open(p / "layers" / "layer_00.safetensors", framework="pt", device="cpu") as f:
            if any(k.endswith(".t1024_p") for k in f.keys()):
                return "t25_1024s"
            if any(k.endswith(".f2_packed_T") for k in f.keys()):
                return "v6_f2"
        return "t25"
    return None


def _ensure_h4_scratch(device: torch.device):
    global _TMP_BUF_H4, _PREFILL_BUF_H4
    if _TMP_BUF_H4 is None:
        _TMP_BUF_H4 = torch.empty((4 * 8 * 248320,), device=device, dtype=torch.float32)
    if _PREFILL_BUF_H4 is None:
        _PREFILL_BUF_H4 = torch.empty((24576 * 4096,), device=device, dtype=torch.float16)
    return _TMP_BUF_H4, _PREFILL_BUF_H4


def _ensure_t25_scratch(device: torch.device):
    global _TMP_BUF_T25, _PREFILL_BUF_T25
    if _TMP_BUF_T25 is None:
        _TMP_BUF_T25 = torch.empty((8 * 262144,), device=device, dtype=torch.float32)
    if _PREFILL_BUF_T25 is None:
        _PREFILL_BUF_T25 = torch.empty((2048 * 21504,), device=device, dtype=torch.float16)
    return _TMP_BUF_T25, _PREFILL_BUF_T25


def _choose_h4_cfg(rows: int, k: int, batch: int) -> tuple[int, int, int]:
    if rows <= 64:
        return 4, 2, 1
    if rows >= 200000:
        return 1, 8, 2
    if rows >= 20000:
        return 1, 2, 1
    if k >= 12000:
        return 2, 2, 1
    if rows >= 12000:
        return 1, 2, 1
    if rows >= 10000:
        return 1, 8, 1
    return 1, 4, 1


def _choose_t25_cfg(rows: int, k: int) -> tuple[int, int]:
    if rows <= 128:
        return 4, 2
    if rows >= 30000:
        return 2, 4
    if k >= 16000:
        return 4, 8
    if rows >= 16000:
        return 4, 4
    if rows >= 14000:
        return 2, 8
    return 4, 8


class WarpBitH4LinearMethod:
    """Drop-in vLLM LinearMethod for WarpBit H4-G128 (FWHT-128 or v0.6 F2-Chirp + zero-LUT Tensor Core)."""

    def __init__(self, rows: int, k: int, use_f2_chirp: bool = False):
        self.rows = rows
        self.k = k
        self.use_f2_chirp = bool(use_f2_chirp)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        lib = get_h4_lib()
        tmp_buf, prefill_buf = _ensure_h4_scratch(x.device)
        orig_shape = x.shape
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        stream = torch.cuda.current_stream().cuda_stream

        if self.use_f2_chirp:
            if hasattr(lib, "launch_h4_f2chirp128_fp16"):
                x_h = torch.empty_like(x2d)
                lib.launch_h4_f2chirp128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)
            else:
                R_f16 = _get_chirp128_f16(x.device)
                x_h = torch.matmul(x2d.view(m, self.k // 128, 128), R_f16).view(m, self.k).contiguous()
        else:
            x_h = torch.empty_like(x2d)
            lib.launch_h4_fwht128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)

        if m <= 32:
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            for m0 in range(0, m, 8):
                m1 = min(m, m0 + 8)
                split, warps, rt = _choose_h4_cfg(self.rows, self.k, m1 - m0)
                lib.launch_h4_project_fp16(
                    layer.h4_qt.data_ptr(), layer.h4_s.data_ptr(),
                    x_h[m0:m1].data_ptr(), y[m0:m1].data_ptr(), tmp_buf.data_ptr(),
                    self.rows, self.k, m1 - m0, split, warps, rt, stream,
                )
        else:
            need = self.rows * self.k
            if need <= prefill_buf.numel():
                w_fp16 = prefill_buf[:need].view(self.rows, self.k)
                lib.launch_h4_decode_from_tiled_fp16(
                    layer.h4_qt.data_ptr(), layer.h4_s.data_ptr(),
                    w_fp16.data_ptr(), self.rows, self.k, stream,
                )
                y = F.linear(x_h, w_fp16)
            else:
                y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
                split, warps, rt = _choose_h4_cfg(self.rows, self.k, 8)
                for m0 in range(0, m, 8):
                    m1 = min(m, m0 + 8)
                    lib.launch_h4_project_fp16(
                        layer.h4_qt.data_ptr(), layer.h4_s.data_ptr(),
                        x_h[m0:m1].data_ptr(), y[m0:m1].data_ptr(), tmp_buf.data_ptr(),
                        self.rows, self.k, m1 - m0, split, warps, rt, stream,
                    )

        if bias is not None:
            y = y + bias
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == x.dtype else out.to(x.dtype)


class WarpBitH4EmbedMethod:
    """Drop-in vLLM VocabParallelEmbedding reading 4.125-bit G128 rows on GPU."""

    def __init__(self, vocab: int, k: int):
        self.vocab = vocab
        self.k = k

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        lib = get_h4_lib()
        ids = input_.reshape(-1).to(torch.int64).contiguous()
        n_tok = int(ids.numel())
        out = torch.empty((n_tok, self.k), device=input_.device, dtype=torch.float16)
        if n_tok > 0:
            stream = torch.cuda.current_stream().cuda_stream
            if hasattr(layer, "cone_mu") and hasattr(lib, "launch_h4_embed_decentered_fp16"):
                lib.launch_h4_embed_decentered_fp16(
                    layer.h4_qr.data_ptr(), layer.h4_s.data_ptr(), layer.cone_mu.data_ptr(),
                    ids.data_ptr(), out.data_ptr(), n_tok, self.k, self.vocab, stream,
                )
            else:
                lib.launch_h4_embed_fp16(
                    layer.h4_qr.data_ptr(), layer.h4_s.data_ptr(),
                    ids.data_ptr(), out.data_ptr(), n_tok, self.k, self.vocab, stream,
                )
        return out.view(*input_.shape, self.k)


class WarpBitT25LinearMethod:
    """2.5-bit 256-state Irwin-Hall Bitshift Trellis dual-pipeline CUDA operator."""

    def __init__(self, rows: int, k: int):
        self.rows = rows
        self.k = k

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        lt = get_t25_lib()
        lh = get_h4_lib()
        tmp_buf, prefill_buf = _ensure_t25_scratch(x.device)
        orig_shape = x.shape
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        stream = torch.cuda.current_stream().cuda_stream

        x_h = torch.empty_like(x2d)
        lh.launch_h4_fwht128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)

        if m <= 8:
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            sp, wp = _choose_t25_cfg(self.rows, self.k)
            lt.launch_t2p5_project_fp16(
                layer.t_u4.data_ptr(), layer.t_u1.data_ptr(), layer.t_s.data_ptr(),
                x_h.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                self.rows, self.k, m, sp, wp, stream,
            )
        else:
            max_chunk = (prefill_buf.numel() // self.k) & ~15
            if self.rows <= max_chunk:
                w_fp16 = prefill_buf[: self.rows * self.k].view(self.rows, self.k)
                lt.launch_t2p5_decode_rows_fp16(
                    layer.t_u4.data_ptr(), layer.t_u1.data_ptr(), layer.t_s.data_ptr(),
                    w_fp16.data_ptr(), 0, self.rows, self.k, stream,
                )
                y = F.linear(x_h, w_fp16)
            else:
                y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
                for r0 in range(0, self.rows, max_chunk):
                    rc = min(max_chunk, self.rows - r0)
                    w_fp16 = prefill_buf[: rc * self.k].view(rc, self.k)
                    lt.launch_t2p5_decode_rows_fp16(
                        layer.t_u4.data_ptr(), layer.t_u1.data_ptr(), layer.t_s.data_ptr(),
                        w_fp16.data_ptr(), r0, rc, self.k, stream,
                    )
                    torch.matmul(x_h, w_fp16.T, out=y[:, r0 : r0 + rc])

        if bias is not None:
            y = y + bias
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == x.dtype else out.to(x.dtype)


def _choose_t25_1024s_splitk(rows: int, k: int, m: int) -> int:
    # 128 threads = 4 warps per 32-row tile; RTX 3060 has 28 SMs (~112 warps/wave)
    rtiles = (rows + 31) // 32
    if m > 1:
        return 1
    if rtiles <= 160 and k >= 10240:
        return 2
    return 1


class WarpBitT25_1024SLinearMethod:
    """WarpBit v0.2 2.50-bit 1024-state Zero-LUT NLFSR-Trellis Warp-Interleaved SoA CUDA operator."""

    def __init__(self, rows: int, k: int, hash_mode: str = "2imul"):
        self.rows = rows
        self.k = k
        self.use_1imul = (hash_mode == "1imul")

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        lt = get_t25_1024s_lib()
        lh = get_h4_lib()
        proj_fn = lt.launch_t25_1024s_1imul_project_fp16 if self.use_1imul else lt.launch_t25_1024s_project_fp16
        dec_fn = lt.launch_t25_1024s_1imul_decode_soa_fp16 if self.use_1imul else lt.launch_t25_1024s_decode_soa_fp16
        tmp_buf, prefill_buf = _ensure_t25_scratch(x.device)
        orig_shape = x.shape
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        stream = torch.cuda.current_stream().cuda_stream

        x_h = torch.empty_like(x2d)
        lh.launch_h4_fwht128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)

        if m <= 8:
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            split_k = _choose_t25_1024s_splitk(self.rows, self.k, m)
            proj_fn(
                layer.t1024_p.data_ptr(), layer.t1024_s0.data_ptr(), layer.t1024_sc.data_ptr(),
                x_h.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                self.rows, self.k, m, split_k, stream,
            )
        else:
            max_chunk = (prefill_buf.numel() // self.k) & ~31
            if self.rows <= max_chunk:
                w_fp16 = prefill_buf[: self.rows * self.k].view(self.rows, self.k)
                dec_fn(
                    layer.t1024_p.data_ptr(), layer.t1024_s0.data_ptr(), layer.t1024_sc.data_ptr(),
                    w_fp16.data_ptr(), 0, self.rows, self.k, stream,
                )
                y = F.linear(x_h, w_fp16)
            else:
                y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
                for r0 in range(0, self.rows, max_chunk):
                    rc = min(max_chunk, self.rows - r0)
                    w_fp16 = prefill_buf[: rc * self.k].view(rc, self.k)
                    dec_fn(
                        layer.t1024_p.data_ptr(), layer.t1024_s0.data_ptr(), layer.t1024_sc.data_ptr(),
                        w_fp16.data_ptr(), r0, rc, self.k, stream,
                    )
                    torch.matmul(x_h, w_fp16.T, out=y[:, r0 : r0 + rc])

        if bias is not None:
            y = y + bias
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == x.dtype else out.to(x.dtype)


class WarpBitH4LmHeadMethod:
    """4.125-bit H4-G128 Tensor Core operator for large-vocab lm_head (FWHT-128, F2-Chirp, or v0.7/v0.8 Rand-Sign H_128)."""

    def __init__(self, rows: int, k: int, use_f2_chirp: bool = False, use_randh128: bool = False):
        self.rows = rows
        self.k = k
        self.use_f2_chirp = bool(use_f2_chirp)
        self.use_randh128 = bool(use_randh128)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        lh = get_h4_lib()
        tmp_buf, _ = _ensure_t25_scratch(x.device)
        orig_shape = x.shape
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        stream = torch.cuda.current_stream().cuda_stream

        if self.use_randh128:
            x_h = torch.empty_like(x2d)
            lh.launch_h4_randh128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)
        elif self.use_f2_chirp:
            if hasattr(lh, "launch_h4_f2chirp128_fp16"):
                x_h = torch.empty_like(x2d)
                lh.launch_h4_f2chirp128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)
            else:
                R_f16 = _get_chirp128_f16(x.device)
                x_h = torch.matmul(x2d.view(m, self.k // 128, 128), R_f16).view(m, self.k).contiguous()
        else:
            x_h = torch.empty_like(x2d)
            lh.launch_h4_fwht128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, stream)
        y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
        for m0 in range(0, m, 8):
            m1 = min(m, m0 + 8)
            lh.launch_h4_project_fp16(
                layer.h4_qt.data_ptr(), layer.h4_s.data_ptr(),
                x_h[m0:m1].data_ptr(), y[m0:m1].data_ptr(), tmp_buf.data_ptr(),
                self.rows, self.k, m1 - m0, 1, 8, 2, stream,
            )
        if bias is not None:
            y = y + bias
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == x.dtype else out.to(x.dtype)


class WarpBitV6F2LinearMethod:
    """Drop-in vLLM LinearMethod for WarpBit v0.6 F2-Chirp + 384B Vault F2-FastReg-v3 + Optional KL Tangent."""

    def __init__(self, rows: int, k: int, bits: int, edge_u32: torch.Tensor):
        self.rows = rows
        self.k = k
        self.n_groups = k // 128
        self.bits = bits
        self.wpg = bits * 2
        self.edge_u32 = edge_u32

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from warpbit.v6._ext import get_f2v3_ext
        ext = get_f2v3_ext()
        lh = get_h4_lib()
        _, prefill_buf = _ensure_t25_scratch(x.device)
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        stream = torch.cuda.current_stream().cuda_stream

        # Zero-SMEM Register-Only F2-Chirp (~3.5 us, 8x faster than cuBLAS bmm!)
        x_rot = torch.empty_like(x2d)
        lh.launch_h4_f2chirp128_fp16(x2d.data_ptr(), x_rot.data_ptr(), m, self.k, stream)

        if m <= 4:
            # v5 Ampere 64KB SMEM-Resident Edge-Table GEMV (2.43x faster than v4, 4.1x faster than cuBLAS BF16!)
            if hasattr(ext, "fused_gemv_v5_smem_fp16") and self.rows >= 2048:
                ilp = 4 if self.rows >= 10240 else 2
                split_k = min(self.n_groups, 8 if self.rows >= 24576 else (12 if self.n_groups >= 96 else 16))
                split_k = max(1, split_k)
                gemv_fn = lambda xv: ext.fused_gemv_v5_smem_fp16(
                    layer.f2_packed_T, layer.f2_s0_T, layer.f2_sc_T,
                    xv, self.edge_u32, self.rows, self.n_groups, self.bits, split_k, ilp, 512,
                )
            else:
                ilp = 2 if self.rows >= 4096 else 1
                split_k = 4 if self.n_groups >= 32 else 2
                gemv_fn = lambda xv: ext.fused_gemv_v4_fp16(
                    layer.f2_packed_T, layer.f2_s0_T, layer.f2_sc_T,
                    xv, self.edge_u32, self.rows, self.n_groups, self.bits, split_k, ilp,
                )
            if m == 1:
                y = gemv_fn(x_rot[0]).unsqueeze(0)
            else:
                y = torch.stack([gemv_fn(x_rot[b]) for b in range(m)], dim=0)
        else:
            # Zero-Permute Direct Transposed FP16 Unpack into shared prefill_buf!
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            max_chunk = min(self.rows, max(256, (prefill_buf.numel() // self.k) & ~15))
            for r0 in range(0, self.rows, max_chunk):
                rc = min(max_chunk, self.rows - r0)
                w_f16 = prefill_buf[: rc * self.k].view(rc, self.k)
                ext.f2_decode_T_rows_fp16_into(
                    layer.f2_packed_T, layer.f2_s0_T, layer.f2_sc_T,
                    self.edge_u32, w_f16, r0, rc, self.bits,
                )
                torch.matmul(x_rot, w_f16.t(), out=y[:, r0 : r0 + rc])

        if hasattr(layer, "tangent_A") and layer.tangent_A is not None:
            corr = F.linear(F.linear(x2d, layer.tangent_B), layer.tangent_A)
            y = y + corr

        if bias is not None:
            y = y + bias.to(torch.float16)
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _choose_256s_cfg(rows: int, k: int, is_2p5: bool) -> tuple[int, int]:
    """Ampere RTX 3060 tuned (split, ratio) for 256S Dual-Pipeline (225.8 GB/s across 64L 27B)."""
    if rows >= 30000:
        return 1, 62
    if k >= 16000:
        return 4, (62 if is_2p5 else 75)
    if rows >= 12000:
        return 4, (75 if is_2p5 else 62)
    if rows >= 10000:
        return (2 if is_2p5 else 4), 62
    return 4, (75 if is_2p5 else 62)


@torch.library.custom_op(
    "warpbit::zc_embed_fp16",
    mutates_args=(),
    schema="(Tensor input_, int qr_dev_ptr, int s_dev_ptr, int vocab, int k, bool use_bf16) -> Tensor",
)
def _zc_embed_fp16_op(
    input_: torch.Tensor, qr_dev_ptr: int, s_dev_ptr: int, vocab: int, k: int, use_bf16: bool
) -> torch.Tensor:
    lh = get_h4_lib()
    ids = input_.reshape(-1).to(torch.int64).contiguous()
    n_tok = int(ids.numel())
    out = torch.empty((n_tok, k), device=input_.device, dtype=torch.float16)
    if n_tok > 0:
        lh.launch_h4_embed_fp16(
            qr_dev_ptr, s_dev_ptr, ids.data_ptr(), out.data_ptr(),
            n_tok, k, vocab, torch.cuda.current_stream().cuda_stream,
        )
    res = out.view(*input_.shape, k)
    return res.to(torch.bfloat16) if use_bf16 else res


@_zc_embed_fp16_op.register_fake
def _zc_embed_fp16_fake(
    input_: torch.Tensor, qr_dev_ptr: int, s_dev_ptr: int, vocab: int, k: int, use_bf16: bool
) -> torch.Tensor:
    return torch.empty((*input_.shape, k), device=input_.device, dtype=torch.bfloat16 if use_bf16 else torch.float16)


@torch.library.custom_op(
    "warpbit::f2_256s_linear",
    mutates_args=(),
    schema="(Tensor x, Tensor dp_q4, Tensor dp_s, Tensor? dp_q1, Tensor? bias, Tensor? v08_wsal, Tensor? v08_cidx, int rows, int k, bool is_2p5, bool is_sc16, bool use_randh128, int sp, int ratio) -> Tensor",
)
def _f2_256s_linear_op(
    x: torch.Tensor,
    dp_q4: torch.Tensor,
    dp_s: torch.Tensor,
    dp_q1: torch.Tensor | None,
    bias: torch.Tensor | None,
    v08_wsal: torch.Tensor | None,
    v08_cidx: torch.Tensor | None,
    rows: int,
    k: int,
    is_2p5: bool,
    is_sc16: bool,
    use_randh128: bool,
    sp: int,
    ratio: int,
) -> torch.Tensor:
    ld = get_f2_256s_lib()
    lh = get_h4_lib()
    tmp_buf, prefill_buf = _ensure_t25_scratch(x.device)
    orig_shape = x.shape
    orig_dtype = x.dtype
    x2d = x.reshape(-1, k)
    if x2d.dtype != torch.float16:
        x2d = x2d.to(torch.float16)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    m = int(x2d.size(0))
    stream = torch.cuda.current_stream().cuda_stream

    has_v08 = v08_wsal is not None and v08_cidx is not None and v08_cidx.numel() > 0
    x_rot = torch.empty_like(x2d)
    x_in_rot = x2d
    if has_v08:
        lv8 = get_v08_lib()
        x_in_rot = torch.empty_like(x2d)
        lv8.launch_v08_copy_and_mask_u16(
            x_in_rot.data_ptr(), x2d.data_ptr(), v08_cidx.data_ptr(), m, k, int(v08_cidx.numel()), stream
        )
    if use_randh128:
        lh.launch_h4_randh128_fp16(x_in_rot.data_ptr(), x_rot.data_ptr(), m, k, stream)
    else:
        lh.launch_h4_f2chirp128_fp16(x_in_rot.data_ptr(), x_rot.data_ptr(), m, k, stream)

    if m == 1:
        y = torch.empty((1, rows), device=x.device, dtype=torch.float16)
        if is_sc16:
            if is_2p5 and dp_q1 is not None:
                ld.launch_f2_256s_2p5_sc16_b1(
                    dp_q4.data_ptr(), dp_q1.data_ptr(), dp_s.data_ptr(),
                    x_rot.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                    rows, k, sp, ratio, stream,
                )
            else:
                ld.launch_f2_256s_2b_sc16_b1(
                    dp_q4.data_ptr(), dp_s.data_ptr(),
                    x_rot.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                    rows, k, sp, ratio, stream,
                )
        elif is_2p5 and dp_q1 is not None:
            ld.launch_f2_256s_2p5_b1(
                dp_q4.data_ptr(), dp_q1.data_ptr(), dp_s.data_ptr(),
                x_rot.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                rows, k, sp, ratio, stream,
            )
        else:
            ld.launch_f2_256s_2b_b1(
                dp_q4.data_ptr(), dp_s.data_ptr(),
                x_rot.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(),
                rows, k, sp, ratio, stream,
            )
    else:
        max_chunk = (prefill_buf.numel() // k) & ~15

        def _dec_rows(w_ptr: int, r0: int, rc: int):
            if is_sc16:
                if is_2p5 and dp_q1 is not None:
                    ld.launch_decode_256s_2p5_sc16_rows(dp_q4.data_ptr(), dp_q1.data_ptr(), dp_s.data_ptr(), w_ptr, r0, rc, k, stream)
                else:
                    ld.launch_decode_256s_2b_sc16_rows(dp_q4.data_ptr(), dp_s.data_ptr(), w_ptr, r0, rc, k, stream)
            elif is_2p5 and dp_q1 is not None:
                ld.launch_decode_256s_2p5_rows(dp_q4.data_ptr(), dp_q1.data_ptr(), dp_s.data_ptr(), w_ptr, r0, rc, k, stream)
            else:
                ld.launch_decode_256s_2b_rows(dp_q4.data_ptr(), dp_s.data_ptr(), w_ptr, r0, rc, k, stream)

        if rows <= max_chunk:
            w_fp16 = prefill_buf[: rows * k].view(rows, k)
            _dec_rows(w_fp16.data_ptr(), 0, rows)
            y = F.linear(x_rot, w_fp16)
        else:
            y = torch.empty((m, rows), device=x.device, dtype=torch.float16)
            for r0 in range(0, rows, max_chunk):
                rc = min(max_chunk, rows - r0)
                w_fp16 = prefill_buf[: rc * k].view(rc, k)
                _dec_rows(w_fp16.data_ptr(), r0, rc)
                torch.matmul(x_rot, w_fp16.t(), out=y[:, r0 : r0 + rc])

    if has_v08:
        lv8 = get_v08_lib()
        lv8.launch_v08_outlier_residual_fp16(
            y.data_ptr(), x2d.data_ptr(), v08_wsal.data_ptr(), v08_cidx.data_ptr(),
            m, rows, k, int(v08_cidx.numel()), stream,
        )

    if bias is not None:
        y = y + bias.to(torch.float16)
    out = y.view(*orig_shape[:-1], rows)
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


@_f2_256s_linear_op.register_fake
def _f2_256s_linear_fake(
    x: torch.Tensor,
    dp_q4: torch.Tensor,
    dp_s: torch.Tensor,
    dp_q1: torch.Tensor | None,
    bias: torch.Tensor | None,
    v08_wsal: torch.Tensor | None,
    v08_cidx: torch.Tensor | None,
    rows: int,
    k: int,
    is_2p5: bool,
    is_sc16: bool,
    use_randh128: bool,
    sp: int,
    ratio: int,
) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], rows), device=x.device, dtype=x.dtype)


class WarpBit256SDualPipeLinearMethod:
    """WarpBit v0.6/v0.8 256-State Dual-Pipeline & ShortChain-16 + Zero-Data Outlier Guard operator."""

    def __init__(
        self,
        rows: int,
        k: int,
        bits_float: float = 2.5,
        kv_dup_rows: int = 0,
        is_sc16: bool = False,
        use_randh128: bool = False,
    ):
        self.rows = rows
        self.k = k
        self.is_2p5 = bits_float >= 2.25
        self.is_sc16 = bool(is_sc16)
        self.use_randh128 = bool(use_randh128)
        self.kv_dup_rows = int(kv_dup_rows)
        self.sp, self.ratio = _choose_256s_cfg(rows, k, self.is_2p5)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        dp_q1 = getattr(layer, "dp_q1", None) if self.is_2p5 else None
        v08_wsal = getattr(layer, "v08_wsal", None)
        v08_cidx = getattr(layer, "v08_cidx", None)
        out = _f2_256s_linear_op(
            x, layer.dp_q4, layer.dp_s, dp_q1, bias, v08_wsal, v08_cidx,
            self.rows, self.k, self.is_2p5, self.is_sc16, self.use_randh128, self.sp, self.ratio,
        )
        if self.kv_dup_rows > 0:
            return torch.cat([out, out[..., -self.kv_dup_rows:]], dim=-1)
        return out


class WarpBitZeroCopyEmbedMethod:
    """4.125-bit G128 embed_tokens in mapped pinned host RAM (0.00 GiB VRAM, CUDA Graph safe)."""

    def __init__(self, qr_dev_ptr: int, s_dev_ptr: int, vocab: int, k: int, out_dtype: torch.dtype = torch.float16):
        self.qr_dev_ptr = qr_dev_ptr
        self.s_dev_ptr = s_dev_ptr
        self.vocab = vocab
        self.k = k
        self.use_bf16 = (out_dtype == torch.bfloat16)

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        return _zc_embed_fp16_op(input_, self.qr_dev_ptr, self.s_dev_ptr, self.vocab, self.k, self.use_bf16)


@contextlib.contextmanager
def _default_dtype(dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _materialize_meta_tensors(model, target_device: torch.device, max_model_len: int | None = None) -> None:
    trim_pos = max(int(max_model_len) + 64, 4096) if max_model_len else None
    for mod in model.modules():
        if trim_pos is not None and hasattr(mod, "_compute_cos_sin_cache") and "cos_sin_cache" in mod._buffers:
            b = mod._buffers["cos_sin_cache"]
            if b is not None and b.ndim >= 2 and b.size(0) > trim_pos:
                cache = mod._compute_cos_sin_cache()[:trim_pos].contiguous().to(target_device)
                mod._buffers["cos_sin_cache"] = cache
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.is_meta:
                new_p = torch.nn.Parameter(
                    torch.empty_like(p, device=target_device), requires_grad=False
                )
                if p.__dict__:
                    new_p.__dict__.update(p.__dict__)
                mod._parameters[pname] = new_p
        for bname, b in list(mod._buffers.items()):
            if b is not None and b.is_meta:
                mod._buffers[bname] = torch.empty_like(b, device=target_device)

    for mod in model.modules():
        if hasattr(mod, "_compute_cos_sin_cache"):
            if hasattr(mod, "cos_sin_cache") and mod.cos_sin_cache is not None:
                cur_len = int(mod.cos_sin_cache.size(0))
                cache = mod._compute_cos_sin_cache()[:cur_len].contiguous().to(target_device)
                mod.cos_sin_cache.copy_(cache)
        if "normalizer" in mod._buffers and mod._buffers["normalizer"] is not None:
            cfg = getattr(mod, "config", None) or getattr(model, "config", None)
            if cfg is not None:
                tcfg = getattr(cfg, "text_config", cfg)
                hsz = getattr(tcfg, "hidden_size", None)
                if hsz:
                    mod._buffers["normalizer"].fill_(float(hsz) ** 0.5)
        if "layer_scalar" in mod._buffers and mod._buffers["layer_scalar"] is not None:
            mod._buffers["layer_scalar"].fill_(1.0)


def _load_h4_v09_model(loader, vllm_config, model_config, prefix: str, h4_dir: Path):
    """Load WarpBit v0.9.1 universal `qweight_u8 + scales` H4 checkpoint directly into vLLM 0.34+."""
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    lib = get_h4_lib()

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    idx = json.loads((h4_dir / "warpbit_h4_v09.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    shard_handles = {
        s: safe_open(h4_dir / s, framework="pt", device="cpu")
        for s in sorted(set(wm.values()))
    }

    def get_t(key: str) -> torch.Tensor:
        return shard_handles[wm[key]].get_tensor(key)

    meta = json.loads((h4_dir / "warpbit_h4_meta.json").read_text(encoding="utf-8"))
    use_f2_chirp = meta.get("rotation") in ("chirp128", "f2_chirp")

    def pack_u8_to_tiled(prefixes: list[str]) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        qs = [get_t(f"{p}.qweight_u8") for p in prefixes]
        ss = [get_t(f"{p}.scales") for p in prefixes]
        q_u8 = torch.cat(qs, dim=0) if len(qs) > 1 else qs[0]
        s_f16 = (torch.cat(ss, dim=0) if len(ss) > 1 else ss[0]).to(device=target_device, dtype=torch.float16).contiguous()
        rows = int(q_u8.size(0))
        k = int(q_u8.size(1)) * 2
        groups = k // 128
        qt = torch.empty((rows // 16, groups, 2, 32, 4), device=target_device, dtype=torch.int32)
        stream = torch.cuda.current_stream(target_device).cuda_stream
        chunk_r = 16384
        for r0 in range(0, rows, chunk_r):
            r1 = min(rows, r0 + chunk_r)
            rc = r1 - r0
            qu = q_u8[r0:r1].to(target_device, non_blocking=True)
            q_i8 = torch.empty((rc, k), device=target_device, dtype=torch.int8)
            q_i8[:, 0::2] = (qu & 0x0F).to(torch.int8) - 8
            q_i8[:, 1::2] = ((qu >> 4) & 0x0F).to(torch.int8) - 8
            lib.launch_h4_pack_tiled(q_i8.data_ptr(), qt[r0 // 16 : r1 // 16].data_ptr(), rc, k, stream)
            del qu, q_i8
        del qs, ss, q_u8
        return qt, s_f16, rows, k

    def attach_fused(mod, prefixes: list[str]):
        qt, s, rows, k = pack_u8_to_tiled(prefixes)
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("h4_qt", qt, persistent=False)
        mod.register_buffer("h4_s", s, persistent=False)
        mod.quant_method = WarpBitH4LinearMethod(rows, k, use_f2_chirp=use_f2_chirp)

    # 1. Cone-Decentered Q4 embed_tokens
    qr = get_t("model.embed_tokens.qweight_u8").to(device=target_device, non_blocking=True).contiguous()
    es = get_t("model.embed_tokens.scales").to(device=target_device, dtype=torch.float16, non_blocking=True).contiguous()
    embed = core.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.register_buffer("h4_qr", qr, persistent=False)
    embed.register_buffer("h4_s", es, persistent=False)
    if "model.embed_tokens.cone_mu" in wm:
        mu = get_t("model.embed_tokens.cone_mu").to(device=target_device, dtype=torch.float16, non_blocking=True).contiguous()
        embed.register_buffer("cone_mu", mu, persistent=False)
    embed.quant_method = WarpBitH4EmbedMethod(int(qr.size(0)), int(qr.size(1) * 2))

    # 2. Quantized lm_head
    attach_fused(lm.lm_head, ["lm_head"])

    # 3. Quantized transformer layer projections (auto-fusing QKV / Gate+Up / QKV+Z for vLLM)
    consumed_prefixes: set[str] = {"model.embed_tokens", "lm_head"}
    for i, layer in enumerate(core.layers):
        lp = f"model.layers.{i}"
        attach_fused(layer.mlp.gate_up_proj, [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"])
        attach_fused(layer.mlp.down_proj, [f"{lp}.mlp.down_proj"])
        consumed_prefixes.update([f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj", f"{lp}.mlp.down_proj"])

        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            attach_fused(layer.linear_attn.in_proj_qkvz, [f"{lp}.linear_attn.in_proj_qkv", f"{lp}.linear_attn.in_proj_z"])
            attach_fused(layer.linear_attn.out_proj, [f"{lp}.linear_attn.out_proj"])
            consumed_prefixes.update([f"{lp}.linear_attn.in_proj_qkv", f"{lp}.linear_attn.in_proj_z", f"{lp}.linear_attn.out_proj"])
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            attach_fused(layer.self_attn.qkv_proj, [f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"])
            attach_fused(layer.self_attn.o_proj, [f"{lp}.self_attn.o_proj"])
            consumed_prefixes.update([f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj", f"{lp}.self_attn.o_proj"])

    _materialize_meta_tensors(model, target_device)

    # 4. Load remaining lossless FP16/FP32 weights (norms, conv1d, A_log, dt_bias, in_proj_ba)
    for i, layer in enumerate(core.layers):
        lp = f"model.layers.{i}"
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            bk = f"{lp}.linear_attn.in_proj_b.weight"
            ak = f"{lp}.linear_attn.in_proj_a.weight"
            if bk in wm and ak in wm:
                w_ba = torch.cat([get_t(bk), get_t(ak)], dim=0).to(device=target_device, dtype=model_config.dtype).contiguous()
                layer.linear_attn.in_proj_ba.weight.data.copy_(w_ba)

    small_weights = []
    for k in wm:
        if k.endswith((".qweight_u8", ".scales", ".cone_mu", ".in_proj_a.weight", ".in_proj_b.weight")):
            continue
        t = get_t(k)
        if t.dtype != torch.float32:
            t = t.to(model_config.dtype)
        small_weights.append((k, t))
    model.load_weights(small_weights)

    shard_handles.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit v0.9 H4-G128] Loaded universal 4.125-bit model from {h4_dir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB",
        flush=True,
    )
    return model.eval()


def _load_h4_model(loader, vllm_config, model_config, prefix: str, h4_dir: Path):
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    files = [
        safe_open(h4_dir / "h4_part1.safetensors", framework="pt", device="cpu"),
        safe_open(h4_dir / "h4_part2.safetensors", framework="pt", device="cpu"),
    ]
    kmap = {}
    for fi, f in enumerate(files):
        for k in f.keys():
            kmap[k] = fi

    def get_t(key: str) -> torch.Tensor:
        return files[kmap[key]].get_tensor(key)

    h4_meta_path = h4_dir / "warpbit_h4_meta.json"
    use_f2_chirp = False
    if h4_meta_path.exists():
        use_f2_chirp = json.loads(h4_meta_path.read_text(encoding="utf-8")).get("rotation") == "f2_chirp"

    def attach_linear(mod, key_prefix: str):
        qt = get_t(f"{key_prefix}.h4_qt").to(device=target_device, non_blocking=True)
        s = get_t(f"{key_prefix}.h4_s").to(device=target_device, non_blocking=True)
        rows, groups = int(s.size(0)), int(s.size(1))
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("h4_qt", qt, persistent=False)
        mod.register_buffer("h4_s", s, persistent=False)
        mod.quant_method = WarpBitH4LinearMethod(rows, groups * 128, use_f2_chirp=use_f2_chirp)

    qr = get_t("embed_tokens.h4_qr").to(device=target_device, non_blocking=True)
    es = get_t("embed_tokens.h4_s").to(device=target_device, non_blocking=True)
    embed = core.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.register_buffer("h4_qr", qr, persistent=False)
    embed.register_buffer("h4_s", es, persistent=False)
    embed.quant_method = WarpBitH4EmbedMethod(int(qr.size(0)), int(qr.size(1) * 2))

    attach_linear(lm.lm_head, "lm_head")

    layer_prefix = "model.language_model.layers"
    if f"{layer_prefix}.0.mlp.gate_up_proj.h4_qt" not in kmap:
        layer_prefix = "model.layers"

    for i, layer in enumerate(core.layers):
        lp = f"{layer_prefix}.{i}"
        attach_linear(layer.mlp.gate_up_proj, f"{lp}.mlp.gate_up_proj")
        attach_linear(layer.mlp.down_proj, f"{lp}.mlp.down_proj")
        if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
            attach_linear(layer.linear_attn.in_proj_qkvz, f"{lp}.linear_attn.in_proj_qkvz")
            attach_linear(layer.linear_attn.in_proj_ba, f"{lp}.linear_attn.in_proj_ba")
            attach_linear(layer.linear_attn.out_proj, f"{lp}.linear_attn.out_proj")
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            attach_linear(layer.self_attn.qkv_proj, f"{lp}.self_attn.qkv_proj")
            attach_linear(layer.self_attn.o_proj, f"{lp}.self_attn.o_proj")

    _materialize_meta_tensors(model, target_device)

    small_weights = []
    for k in kmap.keys():
        if not k.startswith("raw::"):
            continue
        t = get_t(k)
        if t.dtype != torch.float32:
            t = t.to(model_config.dtype)
        small_weights.append((k[len("raw::"):], t))
    model.load_weights(small_weights)

    del files
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit H4-G128] Loaded 4.125-bit model from {h4_dir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB",
        flush=True,
    )
    return model.eval()


def _is_mtp_request(model_config, prefix: str) -> bool:
    return "MTP" in str(getattr(model_config, "architectures", "")) or prefix.startswith("mtp")


def _load_t25_mtp_model(loader, vllm_config, model_config, prefix: str, tdir: Path):
    """Load native Qwen3.5 FP16 MTP weights (0.79 GiB) sharing target's Zero-Copy embed & H4 lm_head!"""
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    mtp_file = tdir / "mtp_fp16.safetensors"
    if not mtp_file.exists():
        raise FileNotFoundError(
            f"Native MTP speculative decoding requires {mtp_file} (810 MiB). "
            "Download it from Jugan1996/Qwen3.5-27B-WarpBit-T2.5 or jugan96/Qwen3.5-27B-WarpBit-T2.5."
        )

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    orig_vpe_init = VocabParallelEmbedding.__init__
    orig_plh_init = ParallelLMHead.__init__

    def _meta_vpe_init(self_m, *a, **kw):
        with torch.device("meta"):
            orig_vpe_init(self_m, *a, **kw)

    def _meta_plh_init(self_m, *a, **kw):
        with torch.device("meta"):
            orig_plh_init(self_m, *a, **kw)

    VocabParallelEmbedding.__init__ = _meta_vpe_init
    ParallelLMHead.__init__ = _meta_plh_init
    try:
        with _default_dtype(model_config.dtype):
            with torch.device(target_device):
                model = loader.create_model(
                    vllm_config=vllm_config, model_config=model_config, prefix=prefix
                )
    finally:
        VocabParallelEmbedding.__init__ = orig_vpe_init
        ParallelLMHead.__init__ = orig_plh_init

    assert _SHARED_EMBED_METHOD is not None and _SHARED_LMHEAD_BUFFERS is not None, (
        "Target WarpBit T2.5 model must be loaded before Qwen3_5MTP!"
    )

    # Share target's Zero-Copy host embed_tokens (0.00 GiB GPU VRAM)
    embed = model.model.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.quant_method = _SHARED_EMBED_METHOD

    # Share target's 4.125-bit H4 lm_head buffers (0.00 GiB extra GPU VRAM)
    qt, sf, rows, k = _SHARED_LMHEAD_BUFFERS
    if hasattr(model.lm_head, "weight"):
        del model.lm_head._parameters["weight"]
    model.lm_head.register_buffer("h4_qt", qt, persistent=False)
    model.lm_head.register_buffer("h4_s", sf, persistent=False)
    model.lm_head.quant_method = WarpBitH4LmHeadMethod(rows, k)

    # Load the 15 native FP16 MTP tensors (0.79 GiB)
    mtp_weights = []
    with safe_open(mtp_file, framework="pt", device="cpu") as f:
        for name in f.keys():
            mtp_weights.append((name, f.get_tensor(name).to(model_config.dtype)))
    model.load_weights(mtp_weights)
    del mtp_weights
    gc.collect()
    torch.cuda.synchronize()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit T2.5-MTP] Loaded {type(model).__name__} from {mtp_file.name} "
        f"in {time.perf_counter() - t0:.2f}s | Total GPU weights={alloc_gb:.2f} GiB "
        "(shared Zero-Copy embed + H4 lm_head!)",
        flush=True,
    )
    return model.eval()


def _load_t25_model(loader, vllm_config, model_config, prefix: str, tdir: Path):
    global _SHARED_EMBED_METHOD, _SHARED_LMHEAD_BUFFERS
    if _is_mtp_request(model_config, prefix):
        return _load_t25_mtp_model(loader, vllm_config, model_config, prefix, tdir)
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    lz = get_zc_lib()

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    # 1. Zero-Copy Mapped Pinned Host Memory 4.125-bit embed_tokens (0.00 GiB GPU VRAM!)
    with safe_open(tdir / "embed_tokens_q4.safetensors", framework="pt", device="cpu") as f:
        qr_cpu = f.get_tensor("embed_tokens.h4_qr").contiguous()
        es_cpu = f.get_tensor("embed_tokens.h4_s").contiguous()
    qr_dev = lz.zc_alloc_and_copy_mapped(qr_cpu.data_ptr(), qr_cpu.numel())
    es_dev = lz.zc_alloc_and_copy_mapped(es_cpu.data_ptr(), es_cpu.numel() * 2)
    vocab_sz, hid_sz = int(qr_cpu.size(0)), int(qr_cpu.size(1) * 2)
    del qr_cpu, es_cpu
    assert qr_dev and es_dev, "cudaHostAllocMapped failed for zero-copy embed_tokens!"
    embed = core.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    _SHARED_EMBED_METHOD = WarpBitZeroCopyEmbedMethod(qr_dev, es_dev, vocab_sz, hid_sz)
    embed.quant_method = _SHARED_EMBED_METHOD

    # 2. 4.125-bit H4-G128 lm_head + final norm
    small_weights = []
    with safe_open(tdir / "lm_head_h4.safetensors", framework="pt", device="cpu") as f:
        qt = f.get_tensor("lm_head.h4_qt").to(target_device, non_blocking=True)
        sf = f.get_tensor("lm_head.h4_s").to(target_device, non_blocking=True)
        if hasattr(lm.lm_head, "weight"):
            del lm.lm_head._parameters["weight"]
        lm.lm_head.register_buffer("h4_qt", qt, persistent=False)
        lm.lm_head.register_buffer("h4_s", sf, persistent=False)
        lm_rows, lm_k = int(sf.size(0)), int(sf.size(1)) * 128
        _SHARED_LMHEAD_BUFFERS = (qt, sf, lm_rows, lm_k)
        lm.lm_head.quant_method = WarpBitH4LmHeadMethod(lm_rows, lm_k)
        for k in f.keys():
            if k.startswith("raw::"):
                small_weights.append((k[len("raw::"):], f.get_tensor(k).to(model_config.dtype)))

    # 3. Decoder layers at 2.5-bit Bitshift Trellis
    def attach_t25(mod, f_obj, key_prefix: str):
        qu4 = f_obj.get_tensor(f"{key_prefix}.t_u4").to(target_device, non_blocking=True)
        qu1 = f_obj.get_tensor(f"{key_prefix}.t_u1").to(target_device, non_blocking=True)
        sf = f_obj.get_tensor(f"{key_prefix}.t_s").to(target_device, non_blocking=True)
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("t_u4", qu4, persistent=False)
        mod.register_buffer("t_u1", qu1, persistent=False)
        mod.register_buffer("t_s", sf, persistent=False)
        mod.quant_method = WarpBitT25LinearMethod(int(sf.size(0)), int(sf.size(1)) * 128)

    for i, layer in enumerate(core.layers):
        with safe_open(tdir / "layers" / f"layer_{i:02d}.safetensors", framework="pt", device="cpu") as f:
            keys = set(f.keys())
            lp = f"model.language_model.layers.{i}"
            if f"{lp}.mlp.gate_up_proj.t_u4" not in keys:
                lp = f"model.layers.{i}"
            attach_t25(layer.mlp.gate_up_proj, f, f"{lp}.mlp.gate_up_proj")
            attach_t25(layer.mlp.down_proj, f, f"{lp}.mlp.down_proj")
            if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                attach_t25(layer.linear_attn.in_proj_qkvz, f, f"{lp}.linear_attn.in_proj_qkvz")
                attach_t25(layer.linear_attn.in_proj_ba, f, f"{lp}.linear_attn.in_proj_ba")
                attach_t25(layer.linear_attn.out_proj, f, f"{lp}.linear_attn.out_proj")
            if hasattr(layer, "self_attn") and layer.self_attn is not None:
                attach_t25(layer.self_attn.qkv_proj, f, f"{lp}.self_attn.qkv_proj")
                attach_t25(layer.self_attn.o_proj, f, f"{lp}.self_attn.o_proj")
            for k in keys:
                if k.startswith("raw::"):
                    t = f.get_tensor(k)
                    if t.dtype != torch.float32:
                        t = t.to(model_config.dtype)
                    small_weights.append((k[len("raw::"):], t))

    _materialize_meta_tensors(model, target_device)
    model.load_weights(small_weights)
    del small_weights
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit T2.5] Loaded 2.5-bit Trellis model from {tdir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB "
        "(embed_tokens=0.00 GiB Zero-Copy!)",
        flush=True,
    )
    return model.eval()


def _pack_1024s_to_soa(
    pk: torch.Tensor, s0: torch.Tensor, sc: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transpose [rows, G, 10] -> [rtiles, G, 10, 32] warp-coalesced SoA once on GPU at load time."""
    rows, groups = int(s0.size(0)), int(s0.size(1))
    rtiles = (rows + 31) // 32
    pad_rows = rtiles * 32 - rows
    pk_g = pk.to(device=device, non_blocking=True)
    s0_g = s0.to(device=device, non_blocking=True)
    # Pre-scale sc by 16.0 / sqrt(85.0) so GEMV divides xs by 16 (zero FP16 overflow!) & skips INV_SQRT85 mul
    sc_g = (sc.to(device=device, dtype=torch.float32, non_blocking=True) * (16.0 / 9.219544457292887)).to(torch.float16)
    if pad_rows > 0:
        pk_g = F.pad(pk_g, (0, 0, 0, 0, 0, pad_rows))
        s0_g = F.pad(s0_g, (0, 0, 0, pad_rows))
        sc_g = F.pad(sc_g, (0, 0, 0, pad_rows))
    pk_soa = pk_g.view(rtiles, 32, groups, 10).permute(0, 2, 3, 1).contiguous()
    s0_soa = s0_g.view(rtiles, 32, groups).permute(0, 2, 1).contiguous()
    sc_soa = sc_g.view(rtiles, 32, groups).permute(0, 2, 1).contiguous()
    return pk_soa, s0_soa, sc_soa


def _load_t25_1024s_model(loader, vllm_config, model_config, prefix: str, tdir: Path):
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    lz = get_zc_lib()

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(
                vllm_config=vllm_config, model_config=model_config, prefix=prefix
            )

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    # 1. Zero-Copy Mapped Pinned Host Memory 4.125-bit embed_tokens (0.00 GiB GPU VRAM!)
    with safe_open(tdir / "embed_tokens_q4.safetensors", framework="pt", device="cpu") as f:
        qr_cpu = f.get_tensor("embed_tokens.h4_qr").contiguous()
        es_cpu = f.get_tensor("embed_tokens.h4_s").contiguous()
    qr_dev = lz.zc_alloc_and_copy_mapped(qr_cpu.data_ptr(), qr_cpu.numel())
    es_dev = lz.zc_alloc_and_copy_mapped(es_cpu.data_ptr(), es_cpu.numel() * 2)
    vocab_sz, hid_sz = int(qr_cpu.size(0)), int(qr_cpu.size(1) * 2)
    del qr_cpu, es_cpu
    assert qr_dev and es_dev, "cudaHostAllocMapped failed for zero-copy embed_tokens!"
    embed = core.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.quant_method = WarpBitZeroCopyEmbedMethod(qr_dev, es_dev, vocab_sz, hid_sz, out_dtype=model_config.dtype)

    # 2. 4.125-bit H4-G128 lm_head + final norm
    small_weights = []
    with safe_open(tdir / "lm_head_h4.safetensors", framework="pt", device="cpu") as f:
        qt = f.get_tensor("lm_head.h4_qt").to(target_device, non_blocking=True)
        sf = f.get_tensor("lm_head.h4_s").to(target_device, non_blocking=True)
        if hasattr(lm.lm_head, "weight"):
            del lm.lm_head._parameters["weight"]
        lm.lm_head.register_buffer("h4_qt", qt, persistent=False)
        lm.lm_head.register_buffer("h4_s", sf, persistent=False)
        lm.lm_head.quant_method = WarpBitH4LmHeadMethod(int(sf.size(0)), int(sf.size(1)) * 128)
        for k in f.keys():
            if k.startswith("raw::"):
                small_weights.append((k[len("raw::"):], f.get_tensor(k).to(model_config.dtype)))

    # 3. Decoder layers at 2.50-bit 1024-State Zero-LUT NLFSR-Trellis
    hash_mode = "2imul"
    meta_file = tdir / "warpbit_v02_meta.json"
    if meta_file.exists():
        hash_mode = json.loads(meta_file.read_text(encoding="utf-8")).get("hash_mode", "2imul")

    def attach_1024s(mod, f_obj, key_prefix: str):
        pk_cpu = f_obj.get_tensor(f"{key_prefix}.t1024_p")
        s0_cpu = f_obj.get_tensor(f"{key_prefix}.t1024_s0")
        sc_cpu = f_obj.get_tensor(f"{key_prefix}.t1024_sc")
        rows, groups = int(sc_cpu.size(0)), int(sc_cpu.size(1))
        pk_soa, s0_soa, sc_soa = _pack_1024s_to_soa(pk_cpu, s0_cpu, sc_cpu, target_device)
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("t1024_p", pk_soa, persistent=False)
        mod.register_buffer("t1024_s0", s0_soa, persistent=False)
        mod.register_buffer("t1024_sc", sc_soa, persistent=False)
        mod.quant_method = WarpBitT25_1024SLinearMethod(rows, groups * 128, hash_mode=hash_mode)

    for i, layer in enumerate(core.layers):
        with safe_open(tdir / "layers" / f"layer_{i:02d}.safetensors", framework="pt", device="cpu") as f:
            keys = set(f.keys())
            lp = f"model.language_model.layers.{i}"
            if f"{lp}.mlp.gate_up_proj.t1024_p" not in keys:
                lp = f"model.layers.{i}"
            attach_1024s(layer.mlp.gate_up_proj, f, f"{lp}.mlp.gate_up_proj")
            attach_1024s(layer.mlp.down_proj, f, f"{lp}.mlp.down_proj")
            if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                attach_1024s(layer.linear_attn.in_proj_qkvz, f, f"{lp}.linear_attn.in_proj_qkvz")
                if f"{lp}.linear_attn.in_proj_ba.t1024_p" in keys:
                    attach_1024s(layer.linear_attn.in_proj_ba, f, f"{lp}.linear_attn.in_proj_ba")
                elif f"raw::{lp}.linear_attn.in_proj_b.weight" in keys and f"raw::{lp}.linear_attn.in_proj_a.weight" in keys:
                    wb = f.get_tensor(f"raw::{lp}.linear_attn.in_proj_b.weight").to(device=target_device, dtype=model_config.dtype)
                    wa = f.get_tensor(f"raw::{lp}.linear_attn.in_proj_a.weight").to(device=target_device, dtype=model_config.dtype)
                    layer.linear_attn.in_proj_ba._parameters["weight"] = torch.nn.Parameter(
                        torch.cat([wb, wa], dim=0).contiguous(), requires_grad=False
                    )
                attach_1024s(layer.linear_attn.out_proj, f, f"{lp}.linear_attn.out_proj")
            if hasattr(layer, "self_attn") and layer.self_attn is not None:
                attach_1024s(layer.self_attn.qkv_proj, f, f"{lp}.self_attn.qkv_proj")
                attach_1024s(layer.self_attn.o_proj, f, f"{lp}.self_attn.o_proj")
            for k in keys:
                if k.startswith("raw::"):
                    if k.endswith(".linear_attn.in_proj_b.weight") or k.endswith(".linear_attn.in_proj_a.weight"):
                        continue
                    t = f.get_tensor(k)
                    if t.dtype != torch.float32:
                        t = t.to(model_config.dtype)
                    small_weights.append((k[len("raw::"):], t))

    _materialize_meta_tensors(model, target_device)
    model.load_weights(small_weights)
    del small_weights
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit v0.2 T2.5-1024S] Loaded 1024-state 0-LUT model from {tdir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB "
        "(embed_tokens=0.00 GiB Zero-Copy!)",
        flush=True,
    )
    return model.eval()


def _load_v6_f2_model(loader, vllm_config, model_config, prefix: str, v6dir: Path):
    """Load a 100% Native WarpBit v0.6 F2-Chirp + 384B Vault F2-FastReg-v3 + Optional KL Tangent model in vLLM."""
    from warpbit.v6 import VaultKey
    from warpbit.v6._ext import get_f2v3_ext

    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    lz = get_zc_lib()
    ext = get_f2v3_ext()

    vk_raw = json.loads((v6dir / "vault_key_384b.json").read_text(encoding="utf-8"))
    vault = VaultKey(
        name=vk_raw["name"],
        p_ord=torch.tensor(vk_raw["p_ord"], dtype=torch.uint8),
        p_pos=torch.tensor(vk_raw["p_pos"], dtype=torch.uint8),
        c_phi=torch.tensor(vk_raw["c_phi"], dtype=torch.int64),
        digest=torch.tensor(vk_raw["digest"], dtype=torch.uint8),
    )
    vault.upload_to_gpu(target_device)
    edge_caches = {b: ext.build_f2_edge_cache(b).to(target_device) for b in (2, 3, 4)}
    meta = json.loads((v6dir / "warpbit_v6_meta.json").read_text(encoding="utf-8"))
    lm_head_chirp = meta.get("lm_head_rotation", "f2_chirp") == "f2_chirp"

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    # 1. Zero-Copy Mapped Pinned Host Memory 4.125-bit embed_tokens (0.00 GiB GPU VRAM!)
    with safe_open(v6dir / "embed_tokens_q4.safetensors", framework="pt", device="cpu") as f:
        qr_cpu = f.get_tensor("embed_tokens.h4_qr").contiguous()
        es_cpu = f.get_tensor("embed_tokens.h4_s").contiguous()
    qr_dev = lz.zc_alloc_and_copy_mapped(qr_cpu.data_ptr(), qr_cpu.numel())
    es_dev = lz.zc_alloc_and_copy_mapped(es_cpu.data_ptr(), es_cpu.numel() * 2)
    vocab_sz, hid_sz = int(qr_cpu.size(0)), int(qr_cpu.size(1) * 2)
    del qr_cpu, es_cpu
    embed = core.embed_tokens
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.quant_method = WarpBitZeroCopyEmbedMethod(qr_dev, es_dev, vocab_sz, hid_sz, out_dtype=model_config.dtype)

    # 2. 4.125-bit H4-Chirp lm_head + final norm
    small_weights = []
    with safe_open(v6dir / "lm_head_h4.safetensors", framework="pt", device="cpu") as f:
        qt = f.get_tensor("lm_head.h4_qt").to(target_device, non_blocking=True)
        sf = f.get_tensor("lm_head.h4_s").to(target_device, non_blocking=True)
        if hasattr(lm.lm_head, "weight"):
            del lm.lm_head._parameters["weight"]
        lm.lm_head.register_buffer("h4_qt", qt, persistent=False)
        lm.lm_head.register_buffer("h4_s", sf, persistent=False)
        lm.lm_head.quant_method = WarpBitH4LmHeadMethod(
            int(sf.size(0)), int(sf.size(1)) * 128, use_f2_chirp=lm_head_chirp, use_randh128=lm_head_randh
        )
        for k in f.keys():
            if k.startswith("raw::"):
                small_weights.append((k[len("raw::"):], f.get_tensor(k).to(model_config.dtype)))

    # 3. Decoder layers in F2-FastReg-v3 (1.00 / 1.50 / 2.00b) + optional KL tangent (A, B)
    def attach_v6(mod, f_obj, keys_set: set[str], key_prefix: str):
        pk_T = f_obj.get_tensor(f"{key_prefix}.f2_packed_T").to(target_device, non_blocking=True)
        s0_T = f_obj.get_tensor(f"{key_prefix}.f2_s0_T").to(target_device, non_blocking=True)
        sc_T = f_obj.get_tensor(f"{key_prefix}.f2_sc_T").to(target_device, non_blocking=True)
        n_groups, wpg, rows = int(pk_T.size(0)), int(pk_T.size(1)), int(pk_T.size(2))
        bits = wpg // 2
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("f2_packed_T", pk_T, persistent=False)
        mod.register_buffer("f2_s0_T", s0_T, persistent=False)
        mod.register_buffer("f2_sc_T", sc_T, persistent=False)
        if f"{key_prefix}.tangent_A" in keys_set:
            mod.register_buffer("tangent_A", f_obj.get_tensor(f"{key_prefix}.tangent_A").to(device=target_device, dtype=model_config.dtype, non_blocking=True), persistent=False)
            mod.register_buffer("tangent_B", f_obj.get_tensor(f"{key_prefix}.tangent_B").to(device=target_device, dtype=model_config.dtype, non_blocking=True), persistent=False)
        mod.quant_method = WarpBitV6F2LinearMethod(rows, n_groups * 128, bits=bits, edge_u32=edge_caches[bits])

    for i, layer in enumerate(core.layers):
        with safe_open(v6dir / "layers" / f"layer_{i:02d}.safetensors", framework="pt", device="cpu") as f:
            keys = set(f.keys())
            lp = f"model.language_model.layers.{i}"
            if f"{lp}.mlp.gate_up_proj.f2_packed_T" not in keys:
                lp = f"model.layers.{i}"
            attach_v6(layer.mlp.gate_up_proj, f, keys, f"{lp}.mlp.gate_up_proj")
            attach_v6(layer.mlp.down_proj, f, keys, f"{lp}.mlp.down_proj")
            if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                attach_v6(layer.linear_attn.in_proj_qkvz, f, keys, f"{lp}.linear_attn.in_proj_qkvz")
                if f"{lp}.linear_attn.in_proj_ba.f2_packed_T" in keys:
                    attach_v6(layer.linear_attn.in_proj_ba, f, keys, f"{lp}.linear_attn.in_proj_ba")
                elif f"raw::{lp}.linear_attn.in_proj_b.weight" in keys and f"raw::{lp}.linear_attn.in_proj_a.weight" in keys:
                    wb = f.get_tensor(f"raw::{lp}.linear_attn.in_proj_b.weight").to(device=target_device, dtype=model_config.dtype)
                    wa = f.get_tensor(f"raw::{lp}.linear_attn.in_proj_a.weight").to(device=target_device, dtype=model_config.dtype)
                    layer.linear_attn.in_proj_ba._parameters["weight"] = torch.nn.Parameter(
                        torch.cat([wb, wa], dim=0).contiguous(), requires_grad=False
                    )
                attach_v6(layer.linear_attn.out_proj, f, keys, f"{lp}.linear_attn.out_proj")
            if hasattr(layer, "self_attn") and layer.self_attn is not None:
                attach_v6(layer.self_attn.qkv_proj, f, keys, f"{lp}.self_attn.qkv_proj")
                attach_v6(layer.self_attn.o_proj, f, keys, f"{lp}.self_attn.o_proj")
            for k in keys:
                if k.startswith("raw::"):
                    if k.endswith(".linear_attn.in_proj_b.weight") or k.endswith(".linear_attn.in_proj_a.weight"):
                        continue
                    t = f.get_tensor(k)
                    if t.dtype != torch.float32:
                        t = t.to(model_config.dtype)
                    small_weights.append((k[len("raw::"):], t))

    _materialize_meta_tensors(model, target_device)
    model.load_weights(small_weights)
    del small_weights
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    print(
        f"[WarpBit v0.6 Native F2-FastReg] Loaded 384B-Vault model from {v6dir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB (embed=0.00 GiB Zero-Copy!)",
        flush=True,
    )
    return model.eval()


def _load_v6_256s_model(loader, vllm_config, model_config, prefix: str, v6dir: Path):
    """Load a WarpBit v0.6 384B-Keyed 256-State Dual-Pipeline (2.00b or 2.50b) model in vLLM."""
    t0 = time.perf_counter()
    target_device = torch.device(vllm_config.device_config.device)
    lz = get_zc_lib()
    ld = get_f2_256s_lib()

    vk_raw = json.loads((v6dir / "vault_key_384b.json").read_text(encoding="utf-8"))
    dA, dB, dH = int(vk_raw["digest"][0]), int(vk_raw["digest"][1]), int(vk_raw["digest"][2])
    c_phi = vk_raw["c_phi"]
    k0 = (int(c_phi[dA & 63]) & 0xFFFFFFFF) | 1
    k1 = int(c_phi[dB & 63]) & 0xFFFFFFFF
    k2 = int(c_phi[dH & 63]) & 0xFFFFFFFF
    k3 = int(c_phi[(dA ^ dB ^ dH) & 63]) & 0xFFFFFFFF
    ld.f2_256s_set_vault_keys(k0, k1, k2, k3)

    meta = json.loads((v6dir / "warpbit_v6_meta.json").read_text(encoding="utf-8"))
    bits_float = float(meta.get("payload_bits", meta.get("bits_float", 2.5)))
    use_randh128 = meta.get("rotation", "f2_chirp") == "rand_sign_h128"
    lm_head_randh = meta.get("lm_head_rotation", "f2_chirp") == "rand_sign_h128"
    lm_head_chirp = meta.get("lm_head_rotation", "f2_chirp") == "f2_chirp"

    with _default_dtype(model_config.dtype):
        with torch.device("meta"):
            model = loader.create_model(vllm_config=vllm_config, model_config=model_config, prefix=prefix)

    lm = model.language_model if hasattr(model, "language_model") else model
    core = lm.model

    # 1. Zero-Copy Mapped Pinned Host Memory 4.125-bit embed_tokens (0.00 GiB GPU VRAM!)
    with safe_open(v6dir / "embed_tokens_q4.safetensors", framework="pt", device="cpu") as f:
        ekeys = set(f.keys())
        k_qr = "embed_tokens.h4_qr" if "embed_tokens.h4_qr" in ekeys else "embed_tokens.q4"
        k_es = "embed_tokens.h4_s" if "embed_tokens.h4_s" in ekeys else "embed_tokens.scales"
        qr_cpu = f.get_tensor(k_qr).contiguous()
        es_cpu = f.get_tensor(k_es).contiguous()
    qr_dev = lz.zc_alloc_and_copy_mapped(qr_cpu.data_ptr(), qr_cpu.numel())
    es_dev = lz.zc_alloc_and_copy_mapped(es_cpu.data_ptr(), es_cpu.numel() * 2)
    vocab_sz, hid_sz = int(qr_cpu.size(0)), int(qr_cpu.size(1) * 2)
    del qr_cpu, es_cpu
    embed = core.embed_tokens
    # Untie lm_head from embed_tokens when tie_word_embeddings=True so embed stays Zero-Copy Q4 while lm_head runs H4-Chirp on GPU!
    if lm.lm_head is embed:
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        with _default_dtype(model_config.dtype), torch.device("meta"):
            lm.lm_head = ParallelLMHead(vocab_sz, hid_sz)
    if hasattr(embed, "weight"):
        del embed._parameters["weight"]
    embed.quant_method = WarpBitZeroCopyEmbedMethod(qr_dev, es_dev, vocab_sz, hid_sz, out_dtype=model_config.dtype)

    # 2. 4.125-bit H4-Chirp lm_head + final norm (+ optional extra_bf16.safetensors)
    small_weights = []
    with safe_open(v6dir / "lm_head_h4.safetensors", framework="pt", device="cpu") as f:
        qt = f.get_tensor("lm_head.h4_qt").to(target_device, non_blocking=True)
        sf = f.get_tensor("lm_head.h4_s").to(target_device, non_blocking=True)
        if hasattr(lm.lm_head, "weight"):
            del lm.lm_head._parameters["weight"]
        lm.lm_head.register_buffer("h4_qt", qt, persistent=False)
        lm.lm_head.register_buffer("h4_s", sf, persistent=False)
        lm.lm_head.quant_method = WarpBitH4LmHeadMethod(
            int(sf.size(0)), int(sf.size(1)) * 128, use_f2_chirp=lm_head_chirp, use_randh128=lm_head_randh
        )
        for k in f.keys():
            if k.startswith("raw::"):
                small_weights.append((k[len("raw::"):], f.get_tensor(k).to(model_config.dtype)))

    extra_bf16 = v6dir / "extra_bf16.safetensors"
    if extra_bf16.exists():
        has_visual = getattr(model, "visual", None) is not None
        with safe_open(extra_bf16, framework="pt", device="cpu") as f:
            for k in f.keys():
                if (k.startswith("visual.") or k.startswith("vision_tower.")) and not has_visual:
                    continue
                t = f.get_tensor(k)
                if t.dtype != torch.float32:
                    t = t.to(model_config.dtype)
                small_weights.append((k, t))

    # 3. Decoder layers in 256S-Native Dual-Pipeline (2.00b / 2.50b) + Optional v0.8 Outlier Guard
    v08_attached_count = 0

    def _set_256s_buffers(
        mod,
        q4: torch.Tensor,
        sc: torch.Tensor,
        q1: torch.Tensor | None,
        kv_dup_rows: int = 0,
        v08_wsal: torch.Tensor | None = None,
        v08_cidx: torch.Tensor | None = None,
        is_sc16: bool = False,
    ):
        nonlocal v08_attached_count
        rows = int(sc.size(0))
        k_in = int(q4.size(1)) * 256 if is_sc16 else int(sc.size(1)) * 128
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("dp_q4", q4, persistent=False)
        mod.register_buffer("dp_s", sc, persistent=False)
        if q1 is not None:
            mod.register_buffer("dp_q1", q1, persistent=False)
        if v08_wsal is not None and v08_cidx is not None and v08_cidx.numel() > 0:
            mod.register_buffer("v08_wsal", v08_wsal.to(device=target_device, dtype=torch.float16).contiguous(), persistent=False)
            mod.register_buffer("v08_cidx", v08_cidx.to(device=target_device, dtype=torch.int32).contiguous(), persistent=False)
            v08_attached_count += 1
        mod.quant_method = WarpBit256SDualPipeLinearMethod(
            rows, k_in, bits_float=2.5 if q1 is not None else 2.0,
            kv_dup_rows=kv_dup_rows, is_sc16=is_sc16, use_randh128=use_randh128,
        )

    def _get_v08_pair(f_obj, keys_set: set[str], key_prefix: str):
        if f"{key_prefix}.v08_wsal" in keys_set and f"{key_prefix}.v08_cidx" in keys_set:
            return f_obj.get_tensor(f"{key_prefix}.v08_wsal"), f_obj.get_tensor(f"{key_prefix}.v08_cidx")
        return None, None

    def _merge_v08_pairs(pairs: list[tuple[torch.Tensor | None, torch.Tensor | None]], row_counts: list[int]):
        if not any(ws is not None for ws, _ in pairs):
            return None, None
        valid_c = [ci for _, ci in pairs if ci is not None and ci.numel() > 0]
        if not valid_c:
            return None, None
        union_c = torch.unique(torch.cat([c.to(torch.int32) for c in valid_c], dim=0), sorted=True)
        k_u = int(union_c.numel())
        tot_rows = sum(row_counts)
        ws_merged = torch.zeros((tot_rows, k_u), dtype=torch.float16)
        r_off = 0
        for (ws, ci), rc in zip(pairs, row_counts):
            if ws is not None and ci is not None and ci.numel() > 0:
                pos = torch.searchsorted(union_c, ci.to(torch.int32))
                ws_merged[r_off : r_off + rc, pos] = ws.to(torch.float16)
            r_off += rc
        return ws_merged, union_c

    def _set_h4_buffers(mod, qt: torch.Tensor, sc: torch.Tensor):
        rows, groups = int(sc.size(0)), int(sc.size(1))
        if hasattr(mod, "weight"):
            del mod._parameters["weight"]
        mod.register_buffer("h4_qt", qt, persistent=False)
        mod.register_buffer("h4_s", sc, persistent=False)
        mod.quant_method = WarpBitH4LinearMethod(rows, groups * 128, use_f2_chirp=True)

    def _get_256s_triple(f_obj, keys_set: set[str], key_prefix: str):
        if f"{key_prefix}.dp_q4" in keys_set:
            q4 = f_obj.get_tensor(f"{key_prefix}.dp_q4")
            is_sc16 = f"{key_prefix}.sc16_s" in keys_set
            sc = f_obj.get_tensor(f"{key_prefix}.sc16_s") if is_sc16 else f_obj.get_tensor(f"{key_prefix}.dp_s")
            q1 = f_obj.get_tensor(f"{key_prefix}.dp_q1") if f"{key_prefix}.dp_q1" in keys_set else None
            return q4, sc, q1, is_sc16
        if f"{key_prefix}.q4" in keys_set:
            q4 = f_obj.get_tensor(f"{key_prefix}.q4")
            sc = f_obj.get_tensor(f"{key_prefix}.scales")
            q1 = f_obj.get_tensor(f"{key_prefix}.q1") if f"{key_prefix}.q1" in keys_set else None
            return q4, sc, q1, False
        return None

    def attach_256s(mod, f_obj, keys_set: set[str], key_prefix: str):
        tri = _get_256s_triple(f_obj, keys_set, key_prefix)
        if tri is not None:
            q4, sc, q1, is_sc16 = tri
            ws, ci = _get_v08_pair(f_obj, keys_set, key_prefix)
            _set_256s_buffers(
                mod,
                q4.to(target_device, non_blocking=True),
                sc.to(target_device, non_blocking=True),
                q1.to(target_device, non_blocking=True) if q1 is not None else None,
                v08_wsal=ws,
                v08_cidx=ci,
                is_sc16=is_sc16,
            )
            return True
        if f"{key_prefix}.h4_qt" in keys_set:
            qt = f_obj.get_tensor(f"{key_prefix}.h4_qt").to(target_device, non_blocking=True)
            sc = f_obj.get_tensor(f"{key_prefix}.h4_s").to(target_device, non_blocking=True)
            _set_h4_buffers(mod, qt, sc)
            return True
        return False

    def attach_256s_fused(mod, f_obj, keys_set: set[str], prefixes: list[str], kv_dup_last: bool = False):
        tris = [_get_256s_triple(f_obj, keys_set, p) for p in prefixes]
        if all(t is not None for t in tris):
            q4 = torch.cat([t[0] for t in tris], dim=0).contiguous().to(target_device, non_blocking=True)
            sc = torch.cat([t[1] for t in tris], dim=0).contiguous().to(target_device, non_blocking=True)
            has_q1 = all(t[2] is not None for t in tris)
            is_sc16 = all(t[3] for t in tris)
            q1 = torch.cat([t[2] for t in tris], dim=0).contiguous().to(target_device, non_blocking=True) if has_q1 else None
            kv_dup = int(tris[-1][1].size(0)) if kv_dup_last else 0
            v08_pairs = [_get_v08_pair(f_obj, keys_set, p) for p in prefixes]
            ws, ci = _merge_v08_pairs(v08_pairs, [int(t[1].size(0)) for t in tris])
            _set_256s_buffers(mod, q4, sc, q1, kv_dup_rows=kv_dup, v08_wsal=ws, v08_cidx=ci, is_sc16=is_sc16)
            return True
        if all(f"{p}.h4_qt" in keys_set for p in prefixes):
            qt = torch.cat([f_obj.get_tensor(f"{p}.h4_qt") for p in prefixes], dim=0).contiguous().to(target_device, non_blocking=True)
            sc = torch.cat([f_obj.get_tensor(f"{p}.h4_s") for p in prefixes], dim=0).contiguous().to(target_device, non_blocking=True)
            _set_h4_buffers(mod, qt, sc)
            return True
        return False

    has_lang_wrapper = hasattr(model, "language_model")
    for i, layer in enumerate(core.layers):
        lpath = v6dir / "layers" / f"layer_{i:02d}.safetensors"
        if not lpath.exists():
            lpath = v6dir / "layers" / f"layer_{i:03d}.safetensors"
        with safe_open(lpath, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            short_mode = any(k.startswith(("mlp.", "self_attn.", "linear_attn.")) for k in keys)
            if short_mode:
                lp = ""
                raw_prefix = f"model.language_model.layers.{i}." if has_lang_wrapper else f"model.layers.{i}."
            else:
                lp = f"model.language_model.layers.{i}."
                if f"{lp}mlp.gate_up_proj.dp_q4" not in keys:
                    lp = f"model.layers.{i}."
                raw_prefix = ""

            # MLP
            if not attach_256s(layer.mlp.gate_up_proj, f, keys, f"{lp}mlp.gate_up_proj"):
                attach_256s_fused(layer.mlp.gate_up_proj, f, keys, [f"{lp}mlp.gate_proj", f"{lp}mlp.up_proj"])
            attach_256s(layer.mlp.down_proj, f, keys, f"{lp}mlp.down_proj")

            # Linear Attention (Qwen3.5/3.8)
            if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
                attach_256s(layer.linear_attn.in_proj_qkvz, f, keys, f"{lp}linear_attn.in_proj_qkvz")
                if f"{lp}linear_attn.in_proj_ba.dp_q4" in keys:
                    attach_256s(layer.linear_attn.in_proj_ba, f, keys, f"{lp}linear_attn.in_proj_ba")
                elif f"raw::{lp}linear_attn.in_proj_b.weight" in keys and f"raw::{lp}linear_attn.in_proj_a.weight" in keys:
                    wb = f.get_tensor(f"raw::{lp}linear_attn.in_proj_b.weight").to(device=target_device, dtype=model_config.dtype)
                    wa = f.get_tensor(f"raw::{lp}linear_attn.in_proj_a.weight").to(device=target_device, dtype=model_config.dtype)
                    layer.linear_attn.in_proj_ba._parameters["weight"] = torch.nn.Parameter(
                        torch.cat([wb, wa], dim=0).contiguous(), requires_grad=False
                    )
                attach_256s(layer.linear_attn.out_proj, f, keys, f"{lp}linear_attn.out_proj")

            # Self Attention (Qwen3.8 / Gemma-4 full + sliding + KV-shared + k_eq_v)
            if hasattr(layer, "self_attn") and layer.self_attn is not None:
                sa = layer.self_attn
                if hasattr(sa, "qkv_proj"):
                    if not attach_256s(sa.qkv_proj, f, keys, f"{lp}self_attn.qkv_proj"):
                        has_v = (f"{lp}self_attn.v_proj.q4" in keys) or (f"{lp}self_attn.v_proj.dp_q4" in keys) or (f"{lp}self_attn.v_proj.h4_qt" in keys)
                        if has_v:
                            attach_256s_fused(sa.qkv_proj, f, keys, [f"{lp}self_attn.q_proj", f"{lp}self_attn.k_proj", f"{lp}self_attn.v_proj"])
                        else:
                            # Gemma-4 k_eq_v layer: store ONLY [q_proj, k_proj] (saves 0.61 GiB VRAM + 10% attn compute!)
                            attach_256s_fused(sa.qkv_proj, f, keys, [f"{lp}self_attn.q_proj", f"{lp}self_attn.k_proj"], kv_dup_last=True)
                elif hasattr(sa, "q_proj"):
                    attach_256s(sa.q_proj, f, keys, f"{lp}self_attn.q_proj")
                attach_256s(sa.o_proj, f, keys, f"{lp}self_attn.o_proj")

            for k in keys:
                if k.startswith("raw::"):
                    if k.endswith(".linear_attn.in_proj_b.weight") or k.endswith(".linear_attn.in_proj_a.weight"):
                        continue
                    t = f.get_tensor(k)
                    if t.dtype != torch.float32:
                        t = t.to(model_config.dtype)
                    rk = k[len("raw::"):]
                    if raw_prefix and not rk.startswith("model."):
                        rk = raw_prefix + rk
                    small_weights.append((rk, t))

    _materialize_meta_tensors(model, target_device, max_model_len=getattr(model_config, "max_model_len", None))
    model.load_weights(small_weights)
    del small_weights
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated(target_device) / (1024 ** 3)
    v08_tag = f" + v0.8 Outlier Guard ({v08_attached_count} projs)" if v08_attached_count > 0 else ""
    print(
        f"[WarpBit {'v0.8' if v08_attached_count > 0 else 'v0.6'} 256S Dual-Pipeline ({bits_float:.2f}b){v08_tag}] "
        f"Loaded 384B-Vault model from {v6dir.name} "
        f"in {time.perf_counter() - t0:.2f}s | GPU weights={alloc_gb:.2f} GiB (embed=0.00 GiB Zero-Copy!)",
        flush=True,
    )
    return model.eval()


def install_vllm_patch() -> bool:
    """Install the unified WarpBit auto-detecting loader hook into vLLM BaseModelLoader."""
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    except ImportError as exc:
        import logging
        logging.getLogger("warpbit.vllm").warning(
            "WarpBit vLLM hook skipped: failed to import vllm BaseModelLoader (%s). "
            "Verify vLLM >= 0.30 is installed.",
            exc,
        )
        return False

    orig_load_model = BaseModelLoader.load_model

    def patched_load_model(self, vllm_config, model_config, prefix: str = ""):
        # Priority 1: explicit WarpBit / legacy env overrides
        for env_key, forced_fmt in (
            ("WARPBIT_MODEL_DIR", None),
            ("N64_H4_DIR", "h4"),
            ("N64_T2P5_DIR", "t25"),
        ):
            val = os.environ.get(env_key, "").strip()
            if val:
                fmt = forced_fmt or detect_checkpoint_format(val)
                if fmt == "h4":
                    return _load_h4_model(self, vllm_config, model_config, prefix, Path(val))
                if fmt == "h4_v09":
                    return _load_h4_v09_model(self, vllm_config, model_config, prefix, Path(val))
                if fmt == "t25":
                    return _load_t25_model(self, vllm_config, model_config, prefix, Path(val))
                if fmt == "t25_1024s":
                    return _load_t25_1024s_model(self, vllm_config, model_config, prefix, Path(val))
                if fmt == "v6_f2":
                    return _load_v6_f2_model(self, vllm_config, model_config, prefix, Path(val))
                if fmt == "v6_256s":
                    return _load_v6_256s_model(self, vllm_config, model_config, prefix, Path(val))

        # Priority 2: self-contained model directory passed directly to `vllm serve` / `LLM(model=...)`
        model_path = getattr(model_config, "model", "")
        if model_path:
            fmt = detect_checkpoint_format(model_path)
            if fmt == "h4":
                return _load_h4_model(self, vllm_config, model_config, prefix, Path(model_path))
            if fmt == "h4_v09":
                return _load_h4_v09_model(self, vllm_config, model_config, prefix, Path(model_path))
            if fmt == "t25":
                return _load_t25_model(self, vllm_config, model_config, prefix, Path(model_path))
            if fmt == "t25_1024s":
                return _load_t25_1024s_model(self, vllm_config, model_config, prefix, Path(model_path))
            if fmt == "v6_f2":
                return _load_v6_f2_model(self, vllm_config, model_config, prefix, Path(model_path))
            if fmt == "v6_256s":
                return _load_v6_256s_model(self, vllm_config, model_config, prefix, Path(model_path))

        # Priority 3: standard vLLM model (AWQ, GPTQ, BF16, FP8, etc.)
        return orig_load_model(self, vllm_config, model_config, prefix=prefix)

    BaseModelLoader.load_model = patched_load_model
    _PATCHED = True
    return True


def register_vllm_plugin() -> None:
    """Standard vLLM general_plugins entry point (`[project.entry-points."vllm.general_plugins"]`)."""
    install_vllm_patch()
