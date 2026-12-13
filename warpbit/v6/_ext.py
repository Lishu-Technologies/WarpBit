"""Lazy-compiled CUDA extension loaders for WarpBit v6 (F2-FastReg-v3 & Polyglot)."""

from __future__ import annotations

import os
from pathlib import Path

_EXT_F2V3 = None
_EXT_POLYGLOT = None


def _v6_build_dir() -> Path:
    env = os.environ.get("WARPBIT_V6_BUILD_DIR", "").strip()
    if env:
        p = Path(env)
    else:
        p = Path(__file__).resolve().parent.parent / "lib" / "_v6_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _csrc_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "csrc"


def _cuda_arch_flags() -> list[str]:
    import torch
    if os.environ.get("CUDA_ARCH"):
        arch = os.environ["CUDA_ARCH"]
    elif torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        arch = f"sm_{cc[0]}{cc[1]}"
    else:
        arch = "sm_86"
    return ["-O3", "--use_fast_math", f"-arch={arch}"]


def get_f2v3_ext():
    """Compile (once, cached) and load WarpBit v6 F2-FastReg-v3 CUDA extension."""
    global _EXT_F2V3
    if _EXT_F2V3 is None:
        from torch.utils.cpp_extension import load

        src = _csrc_dir() / "f2_fastreg_v3.cu"
        if not src.exists():
            raise FileNotFoundError(f"Missing CUDA source: {src}")
        bdir = _v6_build_dir() / "f2v3"
        bdir.mkdir(parents=True, exist_ok=True)
        _EXT_F2V3 = load(
            name="warpbit_v6_f2_fastreg",
            sources=[str(src)],
            extra_cuda_cflags=_cuda_arch_flags(),
            build_directory=str(bdir),
            verbose=False,
        )
    return _EXT_F2V3


def get_polyglot_ext():
    """Compile (once, cached) and load WarpBit v6 Polyglot 2-Way Joint Viterbi CUDA extension."""
    global _EXT_POLYGLOT
    if _EXT_POLYGLOT is None:
        from torch.utils.cpp_extension import load

        src = _csrc_dir() / "polyglot_f2_kernels.cu"
        if not src.exists():
            raise FileNotFoundError(f"Missing CUDA source: {src}")
        bdir = _v6_build_dir() / "polyglot"
        bdir.mkdir(parents=True, exist_ok=True)
        _EXT_POLYGLOT = load(
            name="warpbit_v6_polyglot",
            sources=[str(src)],
            extra_cuda_cflags=_cuda_arch_flags(),
            build_directory=str(bdir),
            verbose=False,
        )
    return _EXT_POLYGLOT
