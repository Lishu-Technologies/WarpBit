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
        p.mkdir(parents=True, exist_ok=True)
        return p
    pkg_dir = Path(__file__).resolve().parent.parent / "lib" / "_v6_ext"
    try:
        pkg_dir.mkdir(parents=True, exist_ok=True)
        probe = pkg_dir / ".write_probe"
        probe.touch()
        probe.unlink(missing_ok=True)
        return pkg_dir
    except OSError:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "warpbit" / "v6_ext"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir


def _csrc_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "csrc"


def _nvcc_version_tuple() -> tuple[int, int]:
    import re
    import shutil
    import subprocess
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc") or ""
    if not nvcc:
        return (12, 8)
    try:
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    return (12, 8)


def _is_hip() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _cuda_arch_tag_and_flags() -> tuple[str, list[str]]:
    import torch
    if _is_hip():
        arch = os.environ.get("ROCM_ARCH", "").strip() or os.environ.get("HIP_ARCH", "").strip()
        if not arch and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gcn = getattr(props, "gcnArchName", "") or ""
            arch = gcn.split(":")[0]
        arch = arch or "gfx1100"
        if not os.environ.get("ROCM_ARCH") and not os.environ.get("HIP_ARCH"):
            os.environ["PYTORCH_ROCM_ARCH"] = arch
        flags = ["-O3", "-D__HIP_PLATFORM_AMD__", f"--offload-arch={arch}"]
        return f"hip_{arch}", flags

    if os.environ.get("CUDA_ARCH"):
        arch = os.environ["CUDA_ARCH"].strip()
    elif torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        arch = f"sm_{cc[0]}{cc[1]}"
    else:
        arch = "sm_86"
    cc_num = int(arch.replace("sm_", "").replace("compute_", "")) if arch.startswith(("sm_", "compute_")) else 86
    nv_maj, nv_min = _nvcc_version_tuple()
    nv_num = nv_maj * 100 + nv_min
    # Forward-compatible SASS+PTX for RTX 30 (sm_86), 40 (sm_89), H100 (sm_90), 50 Blackwell (sm_120)
    if cc_num >= 120 and nv_num < 1208:
        flags = ["-O3", "--use_fast_math", "-gencode=arch=compute_90,code=compute_90"]
        tag = f"{arch}_ptx90"
    elif cc_num >= 90 and nv_num < 1200:
        flags = ["-O3", "--use_fast_math", "-gencode=arch=compute_86,code=compute_86"]
        tag = f"{arch}_ptx86"
    else:
        flags = [
            "-O3",
            "--use_fast_math",
            f"-gencode=arch=compute_{cc_num},code=sm_{cc_num}",
            f"-gencode=arch=compute_{cc_num},code=compute_{cc_num}",
        ]
        tag = arch
    return tag, flags


def get_f2v3_ext():
    """Compile (once, cached per-arch) and load WarpBit v6 F2-FastReg-v3 CUDA extension."""
    global _EXT_F2V3
    if _EXT_F2V3 is None:
        from torch.utils.cpp_extension import load

        src = _csrc_dir() / "f2_fastreg_v3.cu"
        if not src.exists():
            raise FileNotFoundError(f"Missing CUDA source: {src}")
        arch_tag, flags = _cuda_arch_tag_and_flags()
        bdir = _v6_build_dir() / f"f2v3_{arch_tag}"
        bdir.mkdir(parents=True, exist_ok=True)
        _EXT_F2V3 = load(
            name=f"warpbit_v6_f2_fastreg_{arch_tag}",
            sources=[str(src)],
            extra_include_paths=[str(_csrc_dir())],
            extra_cuda_cflags=flags,
            build_directory=str(bdir),
            verbose=False,
        )
    return _EXT_F2V3


def get_polyglot_ext():
    """Compile (once, cached per-arch) and load WarpBit v6 Polyglot 2-Way Joint Viterbi CUDA extension."""
    global _EXT_POLYGLOT
    if _EXT_POLYGLOT is None:
        from torch.utils.cpp_extension import load

        src = _csrc_dir() / "polyglot_f2_kernels.cu"
        if not src.exists():
            raise FileNotFoundError(f"Missing CUDA source: {src}")
        arch_tag, flags = _cuda_arch_tag_and_flags()
        bdir = _v6_build_dir() / f"polyglot_{arch_tag}"
        bdir.mkdir(parents=True, exist_ok=True)
        _EXT_POLYGLOT = load(
            name=f"warpbit_v6_polyglot_{arch_tag}",
            sources=[str(src)],
            extra_include_paths=[str(_csrc_dir())],
            extra_cuda_cflags=flags,
            build_directory=str(bdir),
            verbose=False,
        )
    return _EXT_POLYGLOT
