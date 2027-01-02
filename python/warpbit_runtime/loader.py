# SPDX-License-Identifier: Apache-2.0
"""Pure ctypes C-ABI binding and cross-platform auto-loader for prebuilt WarpBit runtimes.

Binds `csrc/include/warpbit_abi.h` directly without C++ compilation or framework headers.
Supports:
  - Windows x64: NVIDIA CUDA fatbin (RTX 20/30/40/50) & AMD HIP fatbin (RX 7000/9000)
  - Linux / WSL2: NVIDIA CUDA (sm_75/86/89/120) & AMD ROCm/HIP (gfx1100/1201)

Strictly fails fast if no matching native binary can be loaded; never substitutes a
degraded Python implementation.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


class WbStatus(IntEnum):
    OK = 0
    ERR_ARG = -1
    ERR_MEM = -2
    ERR_GPU = -3
    ERR_WS = -4
    ERR_BL = -5
    ERR_DT = -6


class WbDtype(IntEnum):
    FP16 = 0
    BF16 = 1


class WbTier(IntEnum):
    H2 = 0
    H3 = 1
    H4 = 2
    H5 = 3
    H6 = 4
    H8 = 5
    T20 = 6
    T3B2 = 7


RELEASE_BASE_URL = os.environ.get(
    "WARPBIT_RELEASE_BASE_URL",
    "https://github.com/Lishu-Technologies/WarpBit/releases/download/v1.1.1",
).rstrip("/")

SUPPORTED_ARCHES: Dict[str, str] = {
    "sm_75": "libwarpbit_consumer_sm_75.so",
    "sm_86": "libwarpbit_consumer_sm_86.so",
    "sm_89": "libwarpbit_consumer_sm_89.so",
    "sm_120": "libwarpbit_consumer_sm_120.so",
    "gfx1100": "libwarpbit_consumer_gfx1100.so",
    "gfx1201": "libwarpbit_consumer_gfx1201.so",
}

WINDOWS_ARCH_DLLS: Dict[str, str] = {
    "sm_75": "warpbit_consumer_cuda_win64.dll",
    "sm_86": "warpbit_consumer_cuda_win64.dll",
    "sm_89": "warpbit_consumer_cuda_win64.dll",
    "sm_120": "warpbit_consumer_cuda_win64.dll",
    "gfx1100": "warpbit_consumer_hip_win64.dll",
    "gfx1201": "warpbit_consumer_hip_win64.dll",
}

_DLL_DIR_HANDLES: List[object] = []


class _WbCDevInfo(ctypes.Structure):
    _fields_ = [
        ("is_hip", ctypes.c_int32),
        ("cc_major", ctypes.c_int32),
        ("cc_minor", ctypes.c_int32),
        ("has_bf16", ctypes.c_int32),
        ("sm_count", ctypes.c_int32),
        ("l2_cache_bytes", ctypes.c_int64),
        ("total_vram_bytes", ctypes.c_int64),
        ("device_name", ctypes.c_char * 128),
        ("arch_name", ctypes.c_char * 64),
    ]


class _WbCTel(ctypes.Structure):
    _fields_ = [
        ("native_launches", ctypes.c_uint64),
        ("gemv_launches", ctypes.c_uint64),
        ("gemm_launches", ctypes.c_uint64),
        ("fwht_launches", ctypes.c_uint64),
        ("fallback_launches", ctypes.c_uint64),
        ("hot_path_mallocs", ctypes.c_uint64),
    ]


class _WbCTuneRes(ctypes.Structure):
    _fields_ = [
        ("tier", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("best_cfg_id", ctypes.c_int32),
        ("best_gbps", ctypes.c_double),
        ("stream_gbps", ctypes.c_double),
        ("pct_stream", ctypes.c_double),
        ("best_ms", ctypes.c_double),
        ("all_cfg_gbps", ctypes.c_double * 16),
    ]


@dataclass(frozen=True)
class DeviceInfo:
    is_hip: bool
    backend: str
    cc_major: int
    cc_minor: int
    has_bf16: bool
    sm_count: int
    l2_cache_bytes: int
    total_vram_bytes: int
    device_name: str
    arch_name: str


@dataclass(frozen=True)
class Telemetry:
    native_launches: int
    gemv_launches: int
    gemm_launches: int
    fwht_launches: int
    fallback_launches: int
    hot_path_mallocs: int


@dataclass(frozen=True)
class TuneResult:
    tier: int
    dtype: str
    best_cfg_id: int
    best_gbps: float
    stream_gbps: float
    pct_stream: float
    best_ms: float


def _demand(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _normalize_cuda_arch(cc_major: int, cc_minor: int) -> str:
    raw = f"sm_{cc_major}{cc_minor}"
    if raw in SUPPORTED_ARCHES:
        return raw
    if cc_major >= 12:
        return "sm_120"
    if cc_major == 8 and cc_minor >= 9:
        return "sm_89"
    if cc_major == 8:
        return "sm_86"
    if cc_major == 7 and cc_minor >= 5:
        return "sm_75"
    return raw


def _normalize_rocm_arch(gfx_token: str) -> str:
    token = gfx_token.split(":", 1)[0].strip().lower()
    if token in SUPPORTED_ARCHES:
        return token
    if token.startswith("gfx12"):
        return "gfx1201"
    if token.startswith("gfx11"):
        return "gfx1100"
    return token


def expected_library_filename(arch: str, platform: Optional[str] = None) -> str:
    plat = platform or sys.platform
    if plat == "win32":
        return WINDOWS_ARCH_DLLS.get(arch, "warpbit_consumer_cuda_win64.dll")
    return SUPPORTED_ARCHES.get(arch, f"libwarpbit_consumer_{arch}.so")


def detect_gpu_arch() -> Optional[str]:
    """Detect the active consumer GPU architecture (NVIDIA CUDA or AMD ROCm/HIP)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            is_rocm = bool(getattr(getattr(torch, "version", None), "hip", None))
            if is_rocm:
                gcn_arch = getattr(props, "gcnArchName", "")
                if gcn_arch:
                    return _normalize_rocm_arch(str(gcn_arch))
            return _normalize_cuda_arch(int(props.major), int(props.minor))
    except Exception:
        pass

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0].strip()
                parts = first.split(".")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    return _normalize_cuda_arch(int(parts[0]), int(parts[1]))
        except (OSError, subprocess.TimeoutExpired):
            pass

    rocminfo = shutil.which("rocminfo") or shutil.which("hipInfo")
    if rocminfo:
        try:
            proc = subprocess.run(
                [rocminfo],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                match = re.search(r"\b(gfx[0-9a-f]+)\b", proc.stdout, flags=re.IGNORECASE)
                if match:
                    return _normalize_rocm_arch(match.group(1))
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_release_binary(filename: str, dest_dir: Path) -> Optional[Path]:
    """Download a prebuilt runtime binary from GitHub Releases and verify SHA-256."""
    if os.environ.get("WARPBIT_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    part = dest_dir / f"{filename}.part"
    bin_url = f"{RELEASE_BASE_URL}/{filename}"
    sums_url = f"{RELEASE_BASE_URL}/SHA256SUMS.txt"

    expected_sha: Optional[str] = None
    try:
        req_sum = urllib.request.Request(sums_url, headers={"User-Agent": "warpbit-runtime/1.0"})
        with urllib.request.urlopen(req_sum, timeout=20) as resp:
            for line in resp.read().decode("utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].lstrip("*") == filename:
                    expected_sha = parts[0].lower()
                    break
    except Exception:
        expected_sha = None

    try:
        req_bin = urllib.request.Request(bin_url, headers={"User-Agent": "warpbit-runtime/1.0"})
        with urllib.request.urlopen(req_bin, timeout=120) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if expected_sha is not None:
            got_sha = _sha256_file(part)
            _demand(
                got_sha == expected_sha,
                f"SHA-256 mismatch for downloaded {filename}: got {got_sha}, expected {expected_sha}",
            )
        part.replace(target)
        return target.resolve()
    except Exception:
        try:
            if part.exists():
                part.unlink()
        except OSError:
            pass
        return None


def _prepare_windows_dll_search_paths(lib_path: Path) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    candidates: List[Path] = [lib_path.parent]
    extra_env = os.environ.get("WARPBIT_DLL_DIRS", "").strip()
    if extra_env:
        for seg in extra_env.split(os.pathsep):
            if seg.strip():
                candidates.append(Path(seg.strip()))
    try:
        import torch  # type: ignore

        torch_root = Path(torch.__file__).resolve().parent
        torch_lib = torch_root / "lib"
        if torch_lib.is_dir():
            candidates.append(torch_lib)
        site_pkgs = torch_root.parent
        for rel_bin in (
            ("nvidia", "cublas", "bin"),
            ("nvidia", "cuda_runtime", "bin"),
            ("_rocm_sdk_core", "bin"),
        ):
            cand = site_pkgs.joinpath(*rel_bin)
            if cand.is_dir():
                candidates.append(cand)
    except Exception:
        pass
    for env_key in ("CUDA_PATH", "HIP_PATH", "ROCM_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            bdir = Path(val) / "bin"
            if bdir.is_dir():
                candidates.append(bdir)
    for d in candidates:
        if d.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d)))
            except OSError:
                pass


def resolve_native_library(
    lib_path: Optional[str] = None,
    arch: Optional[str] = None,
    extra_search_dirs: Optional[Sequence[str]] = None,
    auto_download: bool = True,
) -> Path:
    """Resolve (or auto-download) the prebuilt WarpBit native runtime library."""
    if lib_path:
        candidate = Path(lib_path).expanduser().resolve()
        _demand(candidate.is_file(), f"WarpBit native library not found at: {candidate}")
        return candidate

    env_path = os.environ.get("WARPBIT_NATIVE_LIB", "").strip()
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        _demand(candidate.is_file(), f"WARPBIT_NATIVE_LIB points to missing file: {candidate}")
        return candidate

    target_arch = arch or detect_gpu_arch()
    _demand(
        bool(target_arch),
        "Could not auto-detect GPU architecture. Pass --lib /path/to/runtime or set WARPBIT_NATIVE_LIB.",
    )
    filename = expected_library_filename(str(target_arch))
    cache_dir = Path.home() / ".cache" / "warpbit" / "v1.1.1"

    search_dirs: List[Path] = []
    env_dir = os.environ.get("WARPBIT_LIB_DIR", "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir).expanduser())
    if extra_search_dirs:
        for d in extra_search_dirs:
            search_dirs.append(Path(d).expanduser())
    search_dirs.extend(
        [
            Path.cwd(),
            Path.cwd() / "lib",
            cache_dir,
            Path("/usr/local/lib"),
        ]
    )

    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate.resolve()

    if auto_download:
        downloaded = _download_release_binary(filename, cache_dir)
        if downloaded is not None and downloaded.is_file():
            return downloaded

    searched = ", ".join(str(p) for p in search_dirs)
    raise FileNotFoundError(
        f"Prebuilt WarpBit runtime '{filename}' (arch={target_arch}) not found in [{searched}]. "
        f"Download '{filename}' from {RELEASE_BASE_URL} and place it in {cache_dir} "
        "or set WARPBIT_NATIVE_LIB."
    )


class ConsumerRuntime:
    """Thin Python wrapper over `csrc/include/warpbit_abi.h`."""

    def __init__(
        self,
        lib_path: Optional[str] = None,
        arch: Optional[str] = None,
        w_scratch_bytes: int = 160 * 1024 * 1024,
        x_rot_bytes: int = 64 * 1024 * 1024,
        create_context: bool = True,
        auto_download: bool = True,
    ) -> None:
        self.lib_path = resolve_native_library(lib_path=lib_path, arch=arch, auto_download=auto_download)
        _prepare_windows_dll_search_paths(self.lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_symbols()
        self._ctx: Optional[ctypes.c_void_p] = None
        if create_context:
            ctx = self._lib.wb_c_ctx_create(ctypes.c_size_t(w_scratch_bytes), ctypes.c_size_t(x_rot_bytes))
            _demand(bool(ctx), f"wb_c_ctx_create failed for library {self.lib_path}")
            self._ctx = ctypes.c_void_p(ctx)

    def _bind_symbols(self) -> None:
        lib = self._lib
        lib.wb_c_ctx_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib.wb_c_ctx_create.restype = ctypes.c_void_p

        lib.wb_c_ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.wb_c_ctx_destroy.restype = None

        lib.wb_c_ctx_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.wb_c_ctx_set_stream.restype = ctypes.c_int32

        lib.wb_c_ctx_get_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WbCDevInfo)]
        lib.wb_c_ctx_get_device_info.restype = ctypes.c_int32

        lib.wb_c_ctx_set_codebooks.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.wb_c_ctx_set_codebooks.restype = ctypes.c_int32

        lib.wb_c_ctx_set_trellis_codebooks.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.wb_c_ctx_set_trellis_codebooks.restype = ctypes.c_int32

        lib.wb_c_ctx_reset_telemetry.argtypes = [ctypes.c_void_p]
        lib.wb_c_ctx_reset_telemetry.restype = None

        lib.wb_c_ctx_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(_WbCTel)]
        lib.wb_c_ctx_get_telemetry.restype = None

        lib.wb_c_fwht_rot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.wb_c_fwht_rot.restype = ctypes.c_int32

        lib.wb_c_g32_linear.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.wb_c_g32_linear.restype = ctypes.c_int32

        lib.wb_c_trellis_linear.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.wb_c_trellis_linear.restype = ctypes.c_int32

        lib.wb_op_measure_stream_gbps.argtypes = [ctypes.c_size_t]
        lib.wb_op_measure_stream_gbps.restype = ctypes.c_double

        lib.wb_op_selftest.argtypes = []
        lib.wb_op_selftest.restype = ctypes.c_int

        tune_args = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_WbCTuneRes),
        ]
        for name in (
            "wb_c_autotune_dequant_g32",
            "wb_c_autotune_gemv_g32",
            "wb_c_autotune_dequant_trellis",
            "wb_c_autotune_gemv_trellis",
        ):
            fn = getattr(lib, name)
            fn.argtypes = tune_args
            fn.restype = ctypes.c_int32

        # v1.1.x opaque LLM engine C-ABI extensions (bound when present in binary)
        self._has_llm_ext = hasattr(lib, "wb_c_weight_create")
        self._has_h6_cb = hasattr(lib, "wb_c_ctx_set_codebook_h6")
        if self._has_llm_ext:
            lib.wb_c_ctx_set_default_rlut16.argtypes = [ctypes.c_void_p]
            lib.wb_c_ctx_set_default_rlut16.restype = ctypes.c_int32

            if self._has_h6_cb:
                lib.wb_c_ctx_set_codebook_h6.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
                lib.wb_c_ctx_set_codebook_h6.restype = ctypes.c_int32

            lib.wb_c_llm_selftest.argtypes = []
            lib.wb_c_llm_selftest.restype = ctypes.c_int

            lib.wb_c_weight_create.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.wb_c_weight_create.restype = ctypes.c_void_p

            lib.wb_c_weight_destroy.argtypes = [ctypes.c_void_p]
            lib.wb_c_weight_destroy.restype = None

            lib.wb_c_weight_linear.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
            ]
            lib.wb_c_weight_linear.restype = ctypes.c_int32

            lib.wb_c_moe_create.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.wb_c_moe_create.restype = ctypes.c_void_p

            lib.wb_c_moe_destroy.argtypes = [ctypes.c_void_p]
            lib.wb_c_moe_destroy.restype = None

            lib.wb_c_moe_forward.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.wb_c_moe_forward.restype = ctypes.c_int32

            lib.wb_c_table_create.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
            ]
            lib.wb_c_table_create.restype = ctypes.c_void_p

            lib.wb_c_table_destroy.argtypes = [ctypes.c_void_p]
            lib.wb_c_table_destroy.restype = None

            lib.wb_c_table_lookup_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.wb_c_table_lookup_f32.restype = ctypes.c_int32

            lib.wb_c_causal_conv1d_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.wb_c_causal_conv1d_fn.restype = ctypes.c_int32

            lib.wb_c_causal_conv1d_update.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.wb_c_causal_conv1d_update.restype = ctypes.c_int32

            lib.wb_c_gdn_forward.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.wb_c_gdn_forward.restype = ctypes.c_int32

    def _require_ctx(self) -> ctypes.c_void_p:
        _demand(self._ctx is not None, "ConsumerRuntime context has not been initialized or was closed.")
        return self._ctx  # type: ignore[return-value]

    def close(self) -> None:
        if self._ctx is not None:
            self._lib.wb_c_ctx_destroy(self._ctx)
            self._ctx = None

    def __enter__(self) -> "ConsumerRuntime":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def selftest(self) -> int:
        rc = int(self._lib.wb_op_selftest())
        _demand(rc == 0, f"wb_op_selftest() failed with rc={rc}")
        return rc

    def require_llm_ext(self) -> None:
        _demand(
            bool(getattr(self, "_has_llm_ext", False)),
            "Loaded native binary does not include v1.1.0 LLM engine symbols. "
            "Update your prebuilt runtime binary from GitHub Releases v1.1.0+.",
        )

    def llm_selftest(self) -> int:
        self.require_llm_ext()
        rc = int(self._lib.wb_c_llm_selftest())
        _demand(rc == 0, f"wb_c_llm_selftest() failed with rc={rc}")
        return rc

    def set_default_rlut16(self) -> None:
        self.require_llm_ext()
        rc = int(self._lib.wb_c_ctx_set_default_rlut16(self._require_ctx()))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_set_default_rlut16 failed with rc={rc}")

    def set_codebook_h6(self, cb64: Sequence[float]) -> None:
        self.require_llm_ext()
        _demand(
            bool(getattr(self, "_has_h6_cb", False)),
            f"Native library {self.lib_path.name} does not expose v1.1.1 H6 codebook support (`wb_c_ctx_set_codebook_h6`).",
        )
        _demand(len(cb64) == 64, f"Expected 64 floats for H6 codebook, got {len(cb64)}")
        arr = (ctypes.c_float * 64)(*[float(v) for v in cb64])
        rc = int(self._lib.wb_c_ctx_set_codebook_h6(self._require_ctx(), arr))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_set_codebook_h6 failed with rc={rc}")

    def weight_create(
        self,
        ggml_tid: int,
        raw_ptr: int,
        n_bytes: int,
        out_features: int,
        in_features: int,
        rot_b: int,
        rs_host_ptr: int = 0,
    ) -> int:
        self.require_llm_ext()
        h = self._lib.wb_c_weight_create(
            self._require_ctx(),
            int(ggml_tid),
            ctypes.c_void_p(raw_ptr),
            ctypes.c_size_t(n_bytes),
            int(out_features),
            int(in_features),
            int(rot_b),
            ctypes.c_void_p(rs_host_ptr) if rs_host_ptr else None,
        )
        _demand(bool(h), f"wb_c_weight_create failed (tid={ggml_tid}, shape=({out_features},{in_features}))")
        return int(h)

    def weight_destroy(self, handle: int) -> None:
        if handle and getattr(self, "_has_llm_ext", False):
            self._lib.wb_c_weight_destroy(ctypes.c_void_p(handle))

    def weight_linear_ptrs(
        self,
        dtype: WbDtype,
        handle: int,
        x_ptr: int,
        bias_ptr: int,
        y_ptr: int,
        m: int,
    ) -> None:
        rc = int(
            self._lib.wb_c_weight_linear(
                self._require_ctx(),
                int(dtype),
                ctypes.c_void_p(handle),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(bias_ptr) if bias_ptr else None,
                ctypes.c_void_p(y_ptr),
                int(m),
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_weight_linear failed with rc={rc}")

    def moe_create(
        self,
        num_experts: int,
        d_ff: int,
        d_in: int,
        gu_rot_b: int,
        dn_rot_b: int,
        rs_gu_ptr: int,
        rs_dn_ptr: int,
        gu_tiers_ptr: int,
        dn_tiers_ptr: int,
        gu_order_ptr: int,
        dn_order_ptr: int,
        n_shards: int,
        shard_roles_ptr: int,
        shard_tids_ptr: int,
        shard_counts_ptr: int,
        shard_host_ptrs_ptr: int,
        shard_byte_lens_ptr: int,
    ) -> int:
        self.require_llm_ext()
        h = self._lib.wb_c_moe_create(
            self._require_ctx(),
            int(num_experts),
            int(d_ff),
            int(d_in),
            int(gu_rot_b),
            int(dn_rot_b),
            ctypes.c_void_p(rs_gu_ptr) if rs_gu_ptr else None,
            ctypes.c_void_p(rs_dn_ptr) if rs_dn_ptr else None,
            ctypes.c_void_p(gu_tiers_ptr),
            ctypes.c_void_p(dn_tiers_ptr),
            ctypes.c_void_p(gu_order_ptr),
            ctypes.c_void_p(dn_order_ptr),
            int(n_shards),
            ctypes.c_void_p(shard_roles_ptr),
            ctypes.c_void_p(shard_tids_ptr),
            ctypes.c_void_p(shard_counts_ptr),
            ctypes.c_void_p(shard_host_ptrs_ptr),
            ctypes.c_void_p(shard_byte_lens_ptr),
        )
        _demand(bool(h), f"wb_c_moe_create failed (num_experts={num_experts}, d_ff={d_ff}, d_in={d_in})")
        return int(h)

    def moe_destroy(self, handle: int) -> None:
        if handle and getattr(self, "_has_llm_ext", False):
            self._lib.wb_c_moe_destroy(ctypes.c_void_p(handle))

    def moe_forward_ptrs(
        self,
        dtype: WbDtype,
        handle: int,
        t_tokens: int,
        top_k: int,
        x_ptr: int,
        top_k_idx_ptr: int,
        top_k_w_ptr: int,
        y_ptr: int,
    ) -> None:
        rc = int(
            self._lib.wb_c_moe_forward(
                self._require_ctx(),
                int(dtype),
                ctypes.c_void_p(handle),
                int(t_tokens),
                int(top_k),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(top_k_idx_ptr),
                ctypes.c_void_p(top_k_w_ptr),
                ctypes.c_void_p(y_ptr),
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_moe_forward failed with rc={rc}")

    def table_create(
        self,
        rows_per_shard: int,
        n_shards: int,
        shard_tids_ptr: int,
        shard_ptrs_ptr: int,
        shard_rows_ptr: int,
        hot_ids_ptr: int,
        n_hot: int,
        hot_h8_ptr: int,
    ) -> int:
        self.require_llm_ext()
        h = self._lib.wb_c_table_create(
            self._require_ctx(),
            int(rows_per_shard),
            int(n_shards),
            ctypes.c_void_p(shard_tids_ptr),
            ctypes.c_void_p(shard_ptrs_ptr),
            ctypes.c_void_p(shard_rows_ptr),
            ctypes.c_void_p(hot_ids_ptr) if hot_ids_ptr else None,
            ctypes.c_int64(n_hot),
            ctypes.c_void_p(hot_h8_ptr) if hot_h8_ptr else None,
        )
        _demand(bool(h), f"wb_c_table_create failed (n_shards={n_shards})")
        return int(h)

    def table_destroy(self, handle: int) -> None:
        if handle and getattr(self, "_has_llm_ext", False):
            self._lib.wb_c_table_destroy(ctypes.c_void_p(handle))

    def table_lookup_f32_ptrs(self, handle: int, flat_ids_ptr: int, count: int, out_f32_ptr: int) -> None:
        rc = int(
            self._lib.wb_c_table_lookup_f32(
                ctypes.c_void_p(handle),
                ctypes.c_void_p(flat_ids_ptr),
                int(count),
                ctypes.c_void_p(out_f32_ptr),
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_table_lookup_f32 failed with rc={rc}")

    def causal_conv1d_fn_ptrs(
        self,
        dtype: WbDtype,
        x_ptr: int,
        w_ptr: int,
        b_ptr: int,
        out_ptr: int,
        batch: int,
        channels: int,
        length: int,
        kernel: int,
        apply_silu: bool,
    ) -> None:
        rc = int(
            self._lib.wb_c_causal_conv1d_fn(
                self._require_ctx(),
                int(dtype),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(b_ptr) if b_ptr else None,
                ctypes.c_void_p(out_ptr),
                int(batch),
                int(channels),
                int(length),
                int(kernel),
                1 if apply_silu else 0,
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_causal_conv1d_fn failed with rc={rc}")

    def causal_conv1d_update_ptrs(
        self,
        dtype: WbDtype,
        x_ptr: int,
        state_ptr: int,
        w_ptr: int,
        b_ptr: int,
        out_ptr: int,
        batch: int,
        channels: int,
        steps: int,
        kernel: int,
        apply_silu: bool,
    ) -> None:
        rc = int(
            self._lib.wb_c_causal_conv1d_update(
                self._require_ctx(),
                int(dtype),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(state_ptr),
                ctypes.c_void_p(w_ptr),
                ctypes.c_void_p(b_ptr) if b_ptr else None,
                ctypes.c_void_p(out_ptr),
                int(batch),
                int(channels),
                int(steps),
                int(kernel),
                1 if apply_silu else 0,
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_causal_conv1d_update failed with rc={rc}")

    def gdn_forward_ptrs(
        self,
        dtype: WbDtype,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        g_ptr: int,
        beta_ptr: int,
        state_io_ptr: int,
        out_ptr: int,
        batch: int,
        seq_len: int,
        h_k: int,
        h_v: int,
        d_k: int,
        d_v: int,
        use_qk_l2norm: bool,
    ) -> None:
        rc = int(
            self._lib.wb_c_gdn_forward(
                self._require_ctx(),
                int(dtype),
                ctypes.c_void_p(q_ptr),
                ctypes.c_void_p(k_ptr),
                ctypes.c_void_p(v_ptr),
                ctypes.c_void_p(g_ptr),
                ctypes.c_void_p(beta_ptr),
                ctypes.c_void_p(state_io_ptr),
                ctypes.c_void_p(out_ptr),
                int(batch),
                int(seq_len),
                int(h_k),
                int(h_v),
                int(d_k),
                int(d_v),
                1 if use_qk_l2norm else 0,
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_gdn_forward failed with rc={rc}")

    def set_stream(self, stream_ptr: int) -> None:
        rc = int(self._lib.wb_c_ctx_set_stream(self._require_ctx(), ctypes.c_void_p(stream_ptr)))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_set_stream failed with rc={rc}")

    def device_info(self) -> DeviceInfo:
        raw = _WbCDevInfo()
        rc = int(self._lib.wb_c_ctx_get_device_info(self._require_ctx(), ctypes.byref(raw)))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_get_device_info failed with rc={rc}")
        is_hip = bool(raw.is_hip)
        return DeviceInfo(
            is_hip=is_hip,
            backend="ROCm/HIP" if is_hip else "CUDA",
            cc_major=int(raw.cc_major),
            cc_minor=int(raw.cc_minor),
            has_bf16=bool(raw.has_bf16),
            sm_count=int(raw.sm_count),
            l2_cache_bytes=int(raw.l2_cache_bytes),
            total_vram_bytes=int(raw.total_vram_bytes),
            device_name=raw.device_name.decode("utf-8", errors="replace").rstrip("\x00"),
            arch_name=raw.arch_name.decode("utf-8", errors="replace").rstrip("\x00"),
        )

    def set_codebooks(self, cb60: Sequence[float]) -> None:
        _demand(len(cb60) == 60, f"Expected 60 float codebook entries, got {len(cb60)}")
        arr = (ctypes.c_float * 60)(*cb60)
        rc = int(self._lib.wb_c_ctx_set_codebooks(self._require_ctx(), arr))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_set_codebooks failed with rc={rc}")

    def set_trellis_codebooks(
        self,
        cb_t20_4096: Optional[Sequence[float]],
        cb_t3b2_2048: Optional[Sequence[float]],
        rlut16: Sequence[float],
    ) -> None:
        _demand(len(rlut16) == 16, f"Expected 16 float ratio-LUT entries, got {len(rlut16)}")
        arr_t20 = None
        if cb_t20_4096 is not None:
            _demand(len(cb_t20_4096) == 4096, f"Expected 4096 floats for cb_t20, got {len(cb_t20_4096)}")
            arr_t20 = (ctypes.c_float * 4096)(*cb_t20_4096)
        arr_t3b2 = None
        if cb_t3b2_2048 is not None:
            _demand(len(cb_t3b2_2048) == 2048, f"Expected 2048 floats for cb_t3b2, got {len(cb_t3b2_2048)}")
            arr_t3b2 = (ctypes.c_float * 2048)(*cb_t3b2_2048)
        arr_rlut = (ctypes.c_float * 16)(*rlut16)
        rc = int(self._lib.wb_c_ctx_set_trellis_codebooks(self._require_ctx(), arr_t20, arr_t3b2, arr_rlut))
        _demand(rc == WbStatus.OK, f"wb_c_ctx_set_trellis_codebooks failed with rc={rc}")

    def reset_telemetry(self) -> None:
        self._lib.wb_c_ctx_reset_telemetry(self._require_ctx())

    def telemetry(self) -> Telemetry:
        raw = _WbCTel()
        self._lib.wb_c_ctx_get_telemetry(self._require_ctx(), ctypes.byref(raw))
        return Telemetry(
            native_launches=int(raw.native_launches),
            gemv_launches=int(raw.gemv_launches),
            gemm_launches=int(raw.gemm_launches),
            fwht_launches=int(raw.fwht_launches),
            fallback_launches=int(raw.fallback_launches),
            hot_path_mallocs=int(raw.hot_path_mallocs),
        )

    def measure_stream_gbps(self, bytes_per_buf: int = 256 * 1024 * 1024) -> float:
        gbps = float(self._lib.wb_op_measure_stream_gbps(ctypes.c_size_t(bytes_per_buf)))
        _demand(gbps > 0.0, f"wb_op_measure_stream_gbps failed (returned {gbps})")
        return gbps

    def _run_autotune(self, fn_name: str, dtype: WbDtype, tier: WbTier, n: int, k: int) -> TuneResult:
        raw = _WbCTuneRes()
        fn = getattr(self._lib, fn_name)
        rc = int(fn(self._require_ctx(), int(dtype), int(tier), int(n), int(k), ctypes.byref(raw)))
        _demand(rc == WbStatus.OK, f"{fn_name}(tier={tier.name}, dtype={dtype.name}, N={n}, K={k}) rc={rc}")
        return TuneResult(
            tier=int(raw.tier),
            dtype="fp16" if int(raw.dtype) == int(WbDtype.FP16) else "bf16",
            best_cfg_id=int(raw.best_cfg_id),
            best_gbps=float(raw.best_gbps),
            stream_gbps=float(raw.stream_gbps),
            pct_stream=float(raw.pct_stream),
            best_ms=float(raw.best_ms),
        )

    def autotune_dequant_g32(self, dtype: WbDtype, tier: WbTier, n: int, k: int) -> TuneResult:
        return self._run_autotune("wb_c_autotune_dequant_g32", dtype, tier, n, k)

    def autotune_gemv_g32(self, dtype: WbDtype, tier: WbTier, n: int, k: int) -> TuneResult:
        return self._run_autotune("wb_c_autotune_gemv_g32", dtype, tier, n, k)

    def autotune_dequant_trellis(self, dtype: WbDtype, tier: WbTier, n: int, k: int) -> TuneResult:
        return self._run_autotune("wb_c_autotune_dequant_trellis", dtype, tier, n, k)

    def autotune_gemv_trellis(self, dtype: WbDtype, tier: WbTier, n: int, k: int) -> TuneResult:
        return self._run_autotune("wb_c_autotune_gemv_trellis", dtype, tier, n, k)

    def g32_linear_ptrs(
        self,
        dtype: WbDtype,
        tier: WbTier,
        m: int,
        n: int,
        k: int,
        x_ptr: int,
        pay_ptr: int,
        sc_ptr: int,
        bias_ptr: int,
        y_ptr: int,
    ) -> None:
        rc = int(
            self._lib.wb_c_g32_linear(
                self._require_ctx(),
                int(dtype),
                int(tier),
                int(m),
                int(n),
                int(k),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(pay_ptr),
                ctypes.c_void_p(sc_ptr),
                ctypes.c_void_p(bias_ptr) if bias_ptr else None,
                ctypes.c_void_p(y_ptr),
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_g32_linear failed with rc={rc}")

    def trellis_linear_ptrs(
        self,
        dtype: WbDtype,
        tier: WbTier,
        m: int,
        n: int,
        k: int,
        x_ptr: int,
        rs_ptr: int,
        rot_b: int,
        raw_tiles_ptr: int,
        bias_ptr: int,
        y_ptr: int,
    ) -> None:
        rc = int(
            self._lib.wb_c_trellis_linear(
                self._require_ctx(),
                int(dtype),
                int(tier),
                int(m),
                int(n),
                int(k),
                ctypes.c_void_p(x_ptr),
                ctypes.c_void_p(rs_ptr) if rs_ptr else None,
                int(rot_b),
                ctypes.c_void_p(raw_tiles_ptr),
                ctypes.c_void_p(bias_ptr) if bias_ptr else None,
                ctypes.c_void_p(y_ptr),
            )
        )
        _demand(rc == WbStatus.OK, f"wb_c_trellis_linear failed with rc={rc}")


def iter_expected_abi_symbols() -> Iterable[str]:
    return (
        "wb_c_ctx_create",
        "wb_c_ctx_destroy",
        "wb_c_ctx_set_stream",
        "wb_c_ctx_get_device_info",
        "wb_c_ctx_set_codebooks",
        "wb_c_ctx_set_trellis_codebooks",
        "wb_c_ctx_reset_telemetry",
        "wb_c_ctx_get_telemetry",
        "wb_c_fwht_rot",
        "wb_c_g32_linear",
        "wb_c_trellis_linear",
        "wb_op_measure_stream_gbps",
        "wb_op_selftest",
        "wb_c_autotune_dequant_g32",
        "wb_c_autotune_gemv_g32",
        "wb_c_autotune_dequant_trellis",
        "wb_c_autotune_gemv_trellis",
    )
