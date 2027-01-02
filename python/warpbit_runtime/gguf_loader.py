# SPDX-License-Identifier: Apache-2.0
"""Memory-mapped GGUF v3 tensor reader and native module binder for WarpBit checkpoints.

Reads standard GGUF v3 headers + embedded lookup tables and hands raw quantized
byte buffers directly to `ConsumerRuntime` (zero Python dequantization, zero fallback).
"""

from __future__ import annotations

import hashlib
import math
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .loader import ConsumerRuntime, WbTier

DEFAULT_ALIGNMENT = 32

# GGML tensor type specs: ggml_id -> (name, block_weights, block_bytes, wb_tier_or_None)
GGML_TYPE_SPECS: Dict[int, Tuple[str, int, int, Optional[WbTier]]] = {
    0: ("F32", 1, 4, None),
    1: ("F16", 1, 2, None),
    30: ("BF16", 1, 2, None),
    65: ("T20", 256, 70, WbTier.T20),
    68: ("T3B2", 256, 102, WbTier.T3B2),
    69: ("H4", 32, 18, WbTier.H4),
    70: ("H5", 32, 22, WbTier.H5),
    71: ("H2", 32, 10, WbTier.H2),
    72: ("H3", 32, 14, WbTier.H3),
    73: ("H8", 32, 34, WbTier.H8),
    74: ("H6", 32, 26, WbTier.H6),
}

_G32_TIDS = frozenset({69, 70, 71, 72, 73, 74})
_TRELLIS_TIDS = frozenset({65, 68})


@dataclass(frozen=True)
class GGUFTensorEntry:
    name: str
    tid: int
    shape: Tuple[int, ...]
    rel_off: int
    nbytes: int


@dataclass(frozen=True)
class ParsedGGUF:
    path: Path
    version: int
    kv: Dict[str, Any]
    tensors: Dict[str, GGUFTensorEntry]
    data_offset: int


def _demand(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _align_up(x: int, align: int = DEFAULT_ALIGNMENT) -> int:
    return ((x + align - 1) // align) * align


def _dec_str(mm: mmap.mmap, pos: int) -> Tuple[str, int]:
    (ln,) = struct.unpack_from("<Q", mm, pos)
    pos += 8
    return mm[pos : pos + ln].decode("utf-8", errors="replace"), pos + ln


def _dec_kv_val(mm: mmap.mmap, pos: int, vtype: int) -> Tuple[Any, int]:
    scalar_fmts = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if vtype in scalar_fmts:
        fmt, sz = scalar_fmts[vtype]
        return struct.unpack_from(fmt, mm, pos)[0], pos + sz
    if vtype == 8:
        return _dec_str(mm, pos)
    if vtype == 9:
        et, cnt = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        if et in scalar_fmts:
            _, sz = scalar_fmts[et]
            return f"<array type={et} len={cnt}>", pos + sz * int(cnt)
        for _ in range(int(cnt)):
            _, pos = _dec_kv_val(mm, pos, int(et))
        return f"<array type={et} len={cnt}>", pos
    raise RuntimeError(f"Unsupported GGUF KV type id: {vtype}")


def parse_gguf_v3(path: str | Path) -> ParsedGGUF:
    """Parse a GGUF v3 header and all tensor offsets without loading payloads."""
    p = Path(path).expanduser().resolve()
    _demand(p.is_file(), f"GGUF file not found: {p}")
    with p.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            _demand(mm[:4] == b"GGUF", f"Invalid GGUF magic in {p}")
            ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, 4)
            _demand(ver in (2, 3), f"Unsupported GGUF version {ver} in {p}")
            pos = 24
            kv: Dict[str, Any] = {}
            for _ in range(int(n_kv)):
                k, pos = _dec_str(mm, pos)
                (vt,) = struct.unpack_from("<I", mm, pos)
                pos += 4
                v, pos = _dec_kv_val(mm, pos, int(vt))
                kv[k] = v

            align = int(kv.get("general.alignment", DEFAULT_ALIGNMENT) or DEFAULT_ALIGNMENT)
            raw_entries: List[Tuple[str, int, Tuple[int, ...], int]] = []
            for _ in range(int(n_tensors)):
                tname, pos = _dec_str(mm, pos)
                (nd,) = struct.unpack_from("<I", mm, pos)
                pos += 4
                dims_rev = [int(struct.unpack_from("<Q", mm, pos + 8 * i)[0]) for i in range(int(nd))]
                pos += 8 * int(nd)
                tid, rel_off = struct.unpack_from("<IQ", mm, pos)
                pos += 12
                raw_entries.append((tname, int(tid), tuple(reversed(dims_rev)), int(rel_off)))

            data_offset = _align_up(pos, align)
            file_size = p.stat().st_size

            # Sort by offset to derive exact fallback byte spans when needed
            ordered = sorted(raw_entries, key=lambda item: item[3])
            next_off: Dict[str, int] = {}
            for idx, (tname, _, _, rel_off) in enumerate(ordered):
                if idx + 1 < len(ordered):
                    next_off[tname] = ordered[idx + 1][3] - rel_off
                else:
                    next_off[tname] = max(0, file_size - data_offset - rel_off)

            tensors: Dict[str, GGUFTensorEntry] = {}
            for tname, tid, shape, rel_off in raw_entries:
                spec = GGML_TYPE_SPECS.get(tid)
                if spec is not None:
                    _, bw, bb, _ = spec
                    numel = math.prod(shape) if shape else 1
                    nbytes = (numel // bw) * bb if (numel % bw == 0) else next_off[tname]
                else:
                    nbytes = next_off[tname]
                tensors[tname] = GGUFTensorEntry(
                    name=tname, tid=tid, shape=shape, rel_off=rel_off, nbytes=int(nbytes)
                )

            return ParsedGGUF(path=p, version=int(ver), kv=kv, tensors=tensors, data_offset=data_offset)


def _dense_bytes_to_torch(raw: bytes, shape: Tuple[int, ...], tid: int):
    import torch

    if tid == 0:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(shape)
    if tid == 1:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).view(shape)
    if tid == 30:
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).view(torch.bfloat16).view(shape)
    raise RuntimeError(f"Unsupported dense GGML type id={tid}")


def repack_g32_aos_to_soa(raw: bytes, rows: int, cols: int, tid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Repack GGUF AoS group-32 blocks `[2B f16 scale | pay]` into SoA `(pay_u8, sc_f16)`."""
    spec = GGML_TYPE_SPECS.get(tid)
    _demand(spec is not None and tid in _G32_TIDS, f"Unsupported G32 GGML type id={tid}")
    _, bw, bb, _ = spec  # type: ignore[misc]
    _demand(cols % bw == 0, f"cols={cols} must be divisible by {bw}")
    nb = rows * (cols // bw)
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * bb).reshape(nb, bb)
    sc = arr[:, :2].copy().view(np.float16).reshape(nb)
    pay = np.ascontiguousarray(arr[:, 2:])
    return pay, sc


def load_embedded_codebooks(parsed: ParsedGGUF, runtime: ConsumerRuntime) -> Dict[str, bool]:
    """Upload any embedded WarpBit lookup tables found inside the GGUF to `runtime`."""
    status = {"g32_cb": False, "trellis_cb": False}
    with parsed.path.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:

            def _read_f32_array(tname: str) -> Optional[np.ndarray]:
                ent = parsed.tensors.get(tname)
                if ent is None:
                    return None
                start = parsed.data_offset + ent.rel_off
                raw = mm[start : start + ent.nbytes]
                if ent.tid == 0:
                    return np.frombuffer(raw, dtype=np.float32).copy()
                if ent.tid == 1:
                    return np.frombuffer(raw, dtype=np.float16).astype(np.float32).copy()
                return None

            cb_h2 = _read_f32_array("warpbit.cb_h2_f16")
            cb_h3 = _read_f32_array("warpbit.cb_h3_f16")
            cb_h4 = _read_f32_array("warpbit.cb_h4_f16")
            cb_h5 = _read_f32_array("warpbit.cb_h5_f16")
            if any(x is not None for x in (cb_h2, cb_h3, cb_h4, cb_h5)):
                cb60 = np.zeros(60, dtype=np.float32)
                cb60[0:4] = cb_h2[:4] if cb_h2 is not None else np.linspace(-1.5, 1.5, 4, dtype=np.float32)
                cb60[4:12] = cb_h3[:8] if cb_h3 is not None else np.linspace(-1.75, 1.75, 8, dtype=np.float32)
                cb60[12:28] = cb_h4[:16] if cb_h4 is not None else np.linspace(-1.875, 1.875, 16, dtype=np.float32)
                cb60[28:60] = cb_h5[:32] if cb_h5 is not None else np.linspace(-1.9375, 1.9375, 32, dtype=np.float32)
                runtime.set_codebooks(cb60.tolist())
                status["g32_cb"] = True

            cb_t20 = _read_f32_array("warpbit.cb_t20_f16")
            cb_t3b2 = _read_f32_array("warpbit.cb_t3b2_f16")
            rlut16 = _read_f32_array("warpbit.rlut16_f32")
            if cb_t20 is not None or cb_t3b2 is not None:
                if rlut16 is None or rlut16.size != 16:
                    rlut16 = np.array([0.1 + 0.06 * i for i in range(16)], dtype=np.float32)
                runtime.set_trellis_codebooks(
                    cb_t20.reshape(-1).tolist() if cb_t20 is not None else None,
                    cb_t3b2.reshape(-1).tolist() if cb_t3b2 is not None else None,
                    rlut16.reshape(-1).tolist(),
                )
                status["trellis_cb"] = True

    return status


def derive_deterministic_randsign(
    ncols: int,
    seed_prefix: str,
    key_str: str,
    device: str = "cuda",
):
    """Reconstruct the deterministic +/-1.0 FP32 sign vector recorded in GGUF KV metadata."""
    import torch

    digest = hashlib.sha256(f"{seed_prefix}{key_str}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = (torch.randint(0, 2, (int(ncols),), generator=gen, dtype=torch.int8) * 2) - 1
    return bits.to(device=device, dtype=torch.float32).contiguous()


VALID_MEMORY_MODES = ("auto", "resident", "pinned_stream")
DEFAULT_STREAM_HEADROOM_GIB = 5.0


def select_memory_mode(
    model_bytes: int,
    device: str = "cuda",
    memory_mode: str = "auto",
    headroom_gib: Optional[float] = None,
    free_vram_bytes: Optional[int] = None,
) -> Tuple[str, int, int]:
    """Choose `resident` vs `pinned_stream` based on real free GPU VRAM headroom.

    Returns `(selected_mode, free_vram_bytes, required_bytes)`.
    """
    mode = (memory_mode or "auto").strip().lower()
    _demand(mode in VALID_MEMORY_MODES, f"Unsupported memory_mode '{memory_mode}'; choose from {VALID_MEMORY_MODES}.")
    if headroom_gib is None:
        env_hr = os.environ.get("WARPBIT_STREAM_HEADROOM_GIB", "").strip()
        headroom_gib = float(env_hr) if env_hr else DEFAULT_STREAM_HEADROOM_GIB
    headroom_bytes = max(0, int(float(headroom_gib) * (1024**3)))
    required_bytes = int(model_bytes) + headroom_bytes

    if free_vram_bytes is None:
        import torch

        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            dev_idx = 0 if dev.index is None else int(dev.index)
            free_vram_bytes, _ = torch.cuda.mem_get_info(dev_idx)
        else:
            free_vram_bytes = 0

    if mode != "auto":
        return mode, int(free_vram_bytes), required_bytes
    if int(free_vram_bytes) >= required_bytes:
        return "resident", int(free_vram_bytes), required_bytes
    return "pinned_stream", int(free_vram_bytes), required_bytes


def load_gguf_tensors_for_runtime(
    gguf_path: str | Path,
    runtime: ConsumerRuntime,
    device: str = "cuda",
    memory_mode: str = "auto",
    headroom_gib: Optional[float] = None,
) -> Tuple[ParsedGGUF, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Load dense weights and quantized descriptors from a WarpBit GGUF file.

    In `resident` mode, quantized tensors reside directly on `device`.
    In `pinned_stream` mode (auto-selected when free VRAM < model + headroom),
    quantized payloads stay in page-locked CPU RAM to minimize VRAM footprint.
    """
    import torch

    parsed = parse_gguf_v3(gguf_path)
    load_embedded_codebooks(parsed, runtime)

    total_payload_bytes = sum(
        ent.nbytes for name, ent in parsed.tensors.items() if not name.startswith("warpbit.")
    )
    resolved_mode, free_vram, req_vram = select_memory_mode(
        model_bytes=total_payload_bytes,
        device=device,
        memory_mode=memory_mode,
        headroom_gib=headroom_gib,
    )
    use_pinned = resolved_mode == "pinned_stream"
    if use_pinned:
        print(
            f"[WarpBit] Auto/selected pinned_stream mode for {parsed.path.name}: "
            f"model={total_payload_bytes / (1024**3):.2f} GiB, "
            f"free_vram={free_vram / (1024**3):.2f} GiB, "
            f"required_with_headroom={req_vram / (1024**3):.2f} GiB",
            flush=True,
        )

    dense_state: Dict[str, Any] = {}
    quant_linears: Dict[str, Dict[str, Any]] = {}
    rot_signs: Dict[str, Any] = {}

    rs_prefix = str(
        parsed.kv.get("warpbit.t3b2_randsign_seed_prefix")
        or parsed.kv.get("warpbit.rs_seed_prefix")
        or ""
    )
    rs_key_fmt = str(parsed.kv.get("warpbit.t3b2_randsign_key_fmt") or "{layer_name}")
    expert_role = str(parsed.kv.get("wan22_i2v.expert_role") or "")
    trellis_rot_block = int(parsed.kv.get("warpbit.t3b2_fwht_block") or 256)

    with parsed.path.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for name, ent in parsed.tensors.items():
                if name.startswith("warpbit."):
                    continue
                start = parsed.data_offset + ent.rel_off
                raw = mm[start : start + ent.nbytes]

                if ent.tid in (0, 1, 30):
                    ten = _dense_bytes_to_torch(raw, ent.shape, ent.tid)
                    if name.endswith(".rot_signs") or name.endswith(".rs"):
                        prefix = name.rsplit(".", 1)[0]
                        rs_cpu = ten.to(dtype=torch.float32).contiguous()
                        rot_signs[prefix] = rs_cpu.pin_memory() if use_pinned else rs_cpu.to(device=device).contiguous()
                    else:
                        dense_state[name] = ten
                elif ent.tid in _G32_TIDS:
                    _demand(len(ent.shape) == 2, f"Expected 2D weight for G32 tensor {name}, got {ent.shape}")
                    rows, cols = ent.shape
                    pay_np, sc_np = repack_g32_aos_to_soa(raw, rows, cols, ent.tid)
                    prefix = name[:-7] if name.endswith(".weight") else name
                    tier = GGML_TYPE_SPECS[ent.tid][3]
                    pay_t = torch.from_numpy(pay_np)
                    sc_t = torch.from_numpy(sc_np)
                    if use_pinned:
                        pay_t = pay_t.contiguous().pin_memory()
                        sc_t = sc_t.contiguous().pin_memory()
                    else:
                        pay_t = pay_t.to(device=device).contiguous()
                        sc_t = sc_t.to(device=device).contiguous()
                    quant_linears[prefix] = {
                        "tier": tier,
                        "out_features": rows,
                        "in_features": cols,
                        "weight_payload": pay_t,
                        "scales": sc_t,
                        "rot_signs": None,
                        "rot_block": 0,
                        "memory_mode": resolved_mode,
                    }
                elif ent.tid in _TRELLIS_TIDS:
                    _demand(len(ent.shape) == 2, f"Expected 2D weight for Trellis tensor {name}, got {ent.shape}")
                    rows, cols = ent.shape
                    prefix = name[:-7] if name.endswith(".weight") else name
                    tier = GGML_TYPE_SPECS[ent.tid][3]
                    raw_u8 = np.frombuffer(raw, dtype=np.uint8).copy()
                    pay_t = torch.from_numpy(raw_u8)
                    if use_pinned:
                        pay_t = pay_t.contiguous().pin_memory()
                    else:
                        pay_t = pay_t.to(device=device).contiguous()
                    quant_linears[prefix] = {
                        "tier": tier,
                        "out_features": rows,
                        "in_features": cols,
                        "weight_payload": pay_t,
                        "scales": None,
                        "rot_signs": None,
                        "rot_block": trellis_rot_block,
                        "memory_mode": resolved_mode,
                    }
                else:
                    raise RuntimeError(f"Unsupported GGML tensor type id={ent.tid} on tensor '{name}'")

    for prefix, rs_ten in rot_signs.items():
        if prefix in quant_linears:
            quant_linears[prefix]["rot_signs"] = rs_ten

    if rs_prefix:
        for prefix, spec in quant_linears.items():
            if spec["tier"] in (WbTier.T20, WbTier.T3B2) and spec["rot_signs"] is None:
                key_str = rs_key_fmt.format(expert_role=expert_role, layer_name=prefix)
                rs_dev = "cpu" if use_pinned else device
                rs_t = derive_deterministic_randsign(
                    ncols=int(spec["in_features"]),
                    seed_prefix=rs_prefix,
                    key_str=key_str,
                    device=rs_dev,
                )
                spec["rot_signs"] = rs_t.pin_memory() if use_pinned else rs_t

    return parsed, dense_state, quant_linears
