# SPDX-License-Identifier: Apache-2.0
"""Unit tests for WarpBit public C-ABI ctypes bindings and GGUF header parser."""

from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
for _p in (str(_REPO_ROOT), str(_PY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from comfyui_warpbit import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from comfyui_warpbit.nodes import _map_wan_diffusers_key_to_comfy  # noqa: E402
from warpbit_runtime.adapters import GGUF_MAGIC, inspect_gguf_header  # noqa: E402
from warpbit_runtime.gguf_loader import parse_gguf_v3, repack_g32_aos_to_soa  # noqa: E402
from warpbit_runtime.loader import (  # noqa: E402
    SUPPORTED_ARCHES,
    WINDOWS_ARCH_DLLS,
    _normalize_cuda_arch,
    _normalize_rocm_arch,
    _WbCDevInfo,
    _WbCTel,
    _WbCTuneRes,
    expected_library_filename,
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


def test_windows_and_linux_library_filenames() -> None:
    assert set(WINDOWS_ARCH_DLLS.keys()) == set(SUPPORTED_ARCHES.keys())
    for nv in ("sm_75", "sm_86", "sm_89", "sm_120"):
        assert expected_library_filename(nv, platform="win32") == "warpbit_consumer_cuda_win64.dll"
        assert expected_library_filename(nv, platform="linux") == f"libwarpbit_consumer_{nv}.so"
    for amd in ("gfx1100", "gfx1201"):
        assert expected_library_filename(amd, platform="win32") == "warpbit_consumer_hip_win64.dll"
        assert expected_library_filename(amd, platform="linux") == f"libwarpbit_consumer_{amd}.so"


def test_repack_g32_aos_to_soa_roundtrip() -> None:
    rows, cols = 4, 64  # 8 blocks of 32
    nb = rows * (cols // 32)
    # H4 = tid 69 -> 18B/block = 2B f16 scale + 16B payload
    scales_in = np.linspace(0.25, 2.0, nb, dtype=np.float16)
    pay_in = np.arange(nb * 16, dtype=np.uint8).reshape(nb, 16)
    aos = np.empty((nb, 18), dtype=np.uint8)
    aos[:, :2] = scales_in.view(np.uint8).reshape(nb, 2)
    aos[:, 2:] = pay_in
    pay_out, sc_out = repack_g32_aos_to_soa(aos.tobytes(), rows, cols, tid=69)
    assert np.array_equal(sc_out, scales_in)
    assert np.array_equal(pay_out, pay_in)


def test_comfyui_nodes_and_wan22_key_mapping() -> None:
    assert "WarpBitLoaderGGUF" in NODE_CLASS_MAPPINGS
    assert "WarpBitRuntimeLoRALoader" in NODE_CLASS_MAPPINGS
    assert set(NODE_CLASS_MAPPINGS.keys()) == set(NODE_DISPLAY_NAME_MAPPINGS.keys())
    assert _map_wan_diffusers_key_to_comfy("blocks.0.attn1.to_q") == "blocks.0.self_attn.q"
    assert _map_wan_diffusers_key_to_comfy("blocks.9.attn2.to_out.0") == "blocks.9.cross_attn.o"
    assert _map_wan_diffusers_key_to_comfy("blocks.3.ffn.net.0.proj") == "blocks.3.ffn.0"
    assert _map_wan_diffusers_key_to_comfy("blocks.3.norm2.weight") == "blocks.3.norm3.weight"
    assert _map_wan_diffusers_key_to_comfy("condition_embedder.time_embedder.linear_1.weight") == "time_embedding.0.weight"
    assert _map_wan_diffusers_key_to_comfy("proj_out.bias") == "head.head.bias"


def test_parse_gguf_v3_with_tensor_entry(tmp_path: Path) -> None:
    sample = tmp_path / "mini_t.gguf"
    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 1, 1))
    # 1 KV
    k = b"general.architecture"
    v = b"wan22_i2v"
    buf.extend(struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v)
    # 1 tensor: F32 shape (4, 8) -> dims stored reversed (8, 4)
    tn = b"proj_out.weight"
    buf.extend(struct.pack("<Q", len(tn)) + tn)
    buf.extend(struct.pack("<IQQ", 2, 8, 4))
    buf.extend(struct.pack("<IQ", 0, 0))
    while len(buf) % 32 != 0:
        buf.append(0)
    buf.extend(np.zeros((4, 8), dtype=np.float32).tobytes())
    sample.write_bytes(bytes(buf))

    parsed = parse_gguf_v3(sample)
    assert parsed.version == 3
    assert parsed.kv["general.architecture"] == "wan22_i2v"
    assert parsed.tensors["proj_out.weight"].shape == (4, 8)
    assert parsed.tensors["proj_out.weight"].nbytes == 128
