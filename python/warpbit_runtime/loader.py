# SPDX-License-Identifier: Apache-2.0
"""Pure ctypes C-ABI binding for prebuilt WarpBit consumer GPU runtimes.

Binds `csrc/include/warpbit_abi.h` directly without requiring C++ compilation
or framework headers. Strictly fails fast if no matching native binary is found;
never substitutes a degraded Python implementation.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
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


SUPPORTED_ARCHES: Dict[str, str] = {
    "sm_75": "libwarpbit_consumer_sm_75.so",
    "sm_86": "libwarpbit_consumer_sm_86.so",
    "sm_89": "libwarpbit_consumer_sm_89.so",
    "sm_120": "libwarpbit_consumer_sm_120.so",
    "gfx1100": "libwarpbit_consumer_gfx1100.so",
    "gfx1201": "libwarpbit_consumer_gfx1201.so",
}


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
    if cc_major == 12:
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


def detect_gpu_arch() -> Optional[str]:
    """Detect the active consumer GPU architecture (NVIDIA CUDA or AMD ROCm)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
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

    rocminfo = shutil.which("rocminfo")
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


def resolve_native_library(
    lib_path: Optional[str] = None,
    arch: Optional[str] = None,
    extra_search_dirs: Optional[Sequence[str]] = None,
) -> Path:
    """Resolve the prebuilt `libwarpbit_consumer_<arch>.so` binary path."""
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
        "Could not auto-detect GPU architecture. Pass --lib /path/to/libwarpbit_consumer_<arch>.so "
        "or set WARPBIT_NATIVE_LIB.",
    )
    filename = SUPPORTED_ARCHES.get(str(target_arch), f"libwarpbit_consumer_{target_arch}.so")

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
            Path.home() / ".cache" / "warpbit" / "lib",
            Path("/usr/local/lib"),
        ]
    )

    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(p) for p in search_dirs)
    raise FileNotFoundError(
        f"Prebuilt WarpBit runtime '{filename}' (arch={target_arch}) not found in [{searched}]. "
        "Download the matching binary from https://github.com/Lishu-Technologies/WarpBit/releases "
        "and place it in ~/.cache/warpbit/lib/ or set WARPBIT_NATIVE_LIB."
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
    ) -> None:
        self.lib_path = resolve_native_library(lib_path=lib_path, arch=arch)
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
