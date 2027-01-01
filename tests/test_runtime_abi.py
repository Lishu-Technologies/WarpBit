# SPDX-License-Identifier: Apache-2.0
"""Unit tests for WarpBit public C-ABI ctypes bindings and GGUF header parser."""

from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path

import pytest

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from warpbit_runtime.adapters import GGUF_MAGIC, inspect_gguf_header  # noqa: E402
from warpbit_runtime.loader import (  # noqa: E402
    SUPPORTED_ARCHES,
    _normalize_cuda_arch,
    _normalize_rocm_arch,
    _WbCDevInfo,
    _WbCTel,
    _WbCTuneRes,
    iter_expected_abi_symbols,
    resolve_native_library,
)


def test_c_abi_struct_sizes() -> None:
    # Verify ctypes layouts match csrc/include/warpbit_abi.h on 64-bit ABIs
    assert ctypes.sizeof(_WbCTel) == 48
    assert ctypes.sizeof(_WbCDevInfo) == 232
    assert ctypes.sizeof(_WbCTuneRes) == 176


def test_supported_consumer_arch_mapping() -> None:
    assert set(SUPPORTED_ARCHES.keys()) == {"sm_75", "sm_86", "sm_89", "sm_120", "gfx1100", "gfx1201"}
    assert _normalize_cuda_arch(7, 5) == "sm_75"
    assert _normalize_cuda_arch(8, 6) == "sm_86"
    assert _normalize_cuda_arch(8, 9) == "sm_89"
    assert _normalize_cuda_arch(12, 0) == "sm_120"
    assert _normalize_rocm_arch("gfx1100:sramecc-:xnack-") == "gfx1100"
    assert _normalize_rocm_arch("gfx1201") == "gfx1201"


def test_expected_abi_symbols_complete() -> None:
    syms = set(iter_expected_abi_symbols())
    assert "wb_c_ctx_create" in syms
    assert "wb_op_selftest" in syms
    assert "wb_c_g32_linear" in syms
    assert "wb_c_trellis_linear" in syms
    assert len(syms) == 17


def test_missing_library_fails_fast(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.so"
    with pytest.raises(RuntimeError):
        resolve_native_library(lib_path=str(missing))


def test_inspect_gguf_header_minimal(tmp_path: Path) -> None:
    sample = tmp_path / "tiny.gguf"
    key = b"general.architecture"
    val = b"qwen"
    payload = bytearray()
    payload.extend(GGUF_MAGIC)
    payload.extend(struct.pack("<IQQ", 3, 2, 1))
    payload.extend(struct.pack("<Q", len(key)))
    payload.extend(key)
    payload.extend(struct.pack("<I", 8))  # GGUF_TYPE_STRING
    payload.extend(struct.pack("<Q", len(val)))
    payload.extend(val)
    sample.write_bytes(bytes(payload))

    summary = inspect_gguf_header(str(sample))
    assert summary.version == 3
    assert summary.tensor_count == 2
    assert summary.kv_count == 1
    assert summary.metadata_preview["general.architecture"] == "qwen"
