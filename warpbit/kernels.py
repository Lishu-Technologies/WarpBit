"""Dynamic ctypes bindings for WarpBit compiled CUDA / ROCm-HIP shared libraries."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

_LIB_H4 = None
_LIB_T25 = None
_LIB_T25_1024S = None
_LIB_F2_256S = None
_LIB_ZC = None
_LIB_INFKV = None
_LIB_V08 = None
_LIB_NEMOTRON = None


def find_lib_dir() -> Path:
    """Locate the directory containing compiled libwarpbit_*.so binaries."""
    candidates = []
    env_dir = os.environ.get("WARPBIT_LIB_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    pkg_dir = Path(__file__).resolve().parent
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "warpbit" / "lib"
    candidates.append(pkg_dir / "lib")
    candidates.append(cache_dir)
    candidates.append(pkg_dir.parent / "csrc")
    for cand in candidates:
        if (cand / "libwarpbit_h4.so").exists() or (cand / "libh4_kernels.so").exists():
            return cand
    return pkg_dir / "lib"


def _resolve_so(primary: str, legacy: str) -> Path:
    lib_dir = find_lib_dir()
    for name in (primary, legacy):
        p = lib_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"WarpBit CUDA library '{primary}' not found in {lib_dir}. "
        "Run `warpbit build` (or `bash csrc/build.sh`) first."
    )


def get_h4_lib() -> ctypes.CDLL:
    global _LIB_H4
    if _LIB_H4 is None:
        p = os.environ.get("WARPBIT_H4_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_h4.so", "libh4_kernels.so")
        lib = ctypes.CDLL(str(so_path))
        lib.launch_h4_fwht128_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        if hasattr(lib, "launch_h4_f2chirp128_fp16"):
            lib.launch_h4_f2chirp128_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_h4_f2chirp128_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(lib, "launch_h4_randh128_fp16"):
            lib.launch_h4_randh128_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_h4_randh128_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(lib, "launch_h4_randh128_keyed_fp16"):
            for sym in ("launch_h4_randh128_keyed_fp16", "launch_h4_randh128_keyed_bf16"):
                getattr(lib, sym).argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.c_void_p,
                ]
        lib.launch_h4_project_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        if hasattr(lib, "launch_h4_project_bf16"):
            lib.launch_h4_project_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ]
        lib.launch_h4_decode_from_tiled_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        if hasattr(lib, "launch_h4_decode_from_tiled_bf16"):
            lib.launch_h4_decode_from_tiled_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        lib.launch_h4_embed_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        if hasattr(lib, "launch_h4_pack_tiled"):
            lib.launch_h4_pack_tiled.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(lib, "launch_h4_embed_decentered_fp16"):
            lib.launch_h4_embed_decentered_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(lib, "launch_bf16_gemv_b1"):
            lib.launch_bf16_gemv_b1.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(lib, "launch_gqa_decode_b1_bf16"):
            for sym in ("launch_gqa_decode_b1_bf16", "launch_gqa_decode_b1_fp16"):
                getattr(lib, sym).argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_void_p,
                ]
        if hasattr(lib, "launch_rmsnorm_fp16"):
            lib.launch_rmsnorm_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
            ]
            lib.launch_residual_rmsnorm_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
            ]
            lib.launch_swiglu_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_qkv_bias_rope_kv_write_fp16.argtypes = [
                ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        if hasattr(lib, "launch_rep_penalty_argmax_fp16"):
            for sym in ("launch_rep_penalty_argmax_fp16", "launch_rep_penalty_argmax_bf16"):
                getattr(lib, sym).argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                ]
        _LIB_H4 = lib
    return _LIB_H4


def get_t25_lib() -> ctypes.CDLL:
    global _LIB_T25
    if _LIB_T25 is None:
        p = os.environ.get("WARPBIT_T25_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_t25.so", "libt2p5_ih.so")
        lib = ctypes.CDLL(str(so_path))
        lib.launch_t2p5_project_fp16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        lib.launch_t2p5_decode_rows_fp16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.t2p5_init_b1.argtypes = []
        lib.t2p5_init_b1()
        _LIB_T25 = lib
    return _LIB_T25


def get_t25_1024s_lib() -> ctypes.CDLL:
    """Load the WarpBit v0.2 1024-state Zero-LUT NLFSR-Trellis 2.50-bit CUDA library."""
    global _LIB_T25_1024S
    if _LIB_T25_1024S is None:
        p = os.environ.get("WARPBIT_T25_1024S_LIB", "").strip()
        if p:
            so_path = Path(p)
        else:
            pkg_dir = Path(__file__).resolve().parent
            cands = [
                find_lib_dir() / "libwarpbit_t25_1024s.so",
                pkg_dir / "lib" / "libwarpbit_t25_1024s.so",
                pkg_dir / "csrc" / "libwarpbit_t25_1024s.so",
            ]
            so_path = next((c for c in cands if c.exists()), cands[0])
            if not so_path.exists():
                raise FileNotFoundError(f"libwarpbit_t25_1024s.so not found in {cands}")
        lib = ctypes.CDLL(str(so_path))
        lib.launch_viterbi_t25_1024s_fast.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_t25_1024s_decode_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        for sym in ("launch_t25_1024s_project_fp16", "launch_t25_1024s_1imul_project_fp16"):
            if hasattr(lib, sym):
                getattr(lib, sym).argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p,
                ]
        for sym in ("launch_t25_1024s_decode_soa_fp16", "launch_t25_1024s_1imul_decode_soa_fp16"):
            if hasattr(lib, sym):
                getattr(lib, sym).argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
        _LIB_T25_1024S = lib
    return _LIB_T25_1024S


def get_f2_256s_lib() -> ctypes.CDLL:
    """Load the WarpBit v0.6 384B-Keyed 256-State Dual-Pipeline (2.00b & 2.50b) CUDA library."""
    global _LIB_F2_256S
    if _LIB_F2_256S is None:
        p = os.environ.get("WARPBIT_256S_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_256s.so", "libf2_256s.so")
        lib = ctypes.CDLL(str(so_path))
        lib.f2_256s_set_vault_keys.argtypes = [ctypes.c_uint32] * 4
        lib.launch_viterbi_256s_2b.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        lib.launch_pack_256s_2b.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.launch_decode_256s_2b_rows.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.launch_f2_256s_2b_b1.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        lib.launch_viterbi_256s_2p5.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        lib.launch_pack_256s_2p5.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.launch_decode_256s_2p5_rows.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.launch_f2_256s_2p5_b1.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        if hasattr(lib, "launch_f2_256s_2b_moe_b1"):
            lib.launch_f2_256s_2b_moe_b1.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        if hasattr(lib, "launch_f2_256s_2p5_moe_b1"):
            lib.launch_f2_256s_2p5_moe_b1.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            lib.launch_f2_moe_act_pad_fp16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.launch_f2_moe_weighted_reduce.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        if hasattr(lib, "launch_viterbi_256s_2b_sc16"):
            lib.launch_viterbi_256s_2b_sc16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
            lib.launch_viterbi_256s_2p5_sc16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
            lib.launch_decode_256s_2b_sc16_rows.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.launch_decode_256s_2p5_sc16_rows.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            lib.launch_f2_256s_2b_sc16_b1.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            lib.launch_f2_256s_2p5_sc16_b1.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        _LIB_F2_256S = lib
    return _LIB_F2_256S


def get_zc_lib() -> ctypes.CDLL:
    global _LIB_ZC
    if _LIB_ZC is None:
        p = os.environ.get("WARPBIT_ZC_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_zc.so", "libzc_embed.so")
        lib = ctypes.CDLL(str(so_path))
        lib.zc_alloc_and_copy_mapped.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.zc_alloc_and_copy_mapped.restype = ctypes.c_void_p
        if hasattr(lib, "zc_free_mapped"):
            lib.zc_free_mapped.argtypes = [ctypes.c_void_p]
            lib.zc_free_mapped.restype = ctypes.c_int
        lib.launch_zc_embed_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB_ZC = lib
    return _LIB_ZC


def get_infkv_lib() -> ctypes.CDLL:
    """Load the WarpBit v0.6 WarpInf-F2 384B-Vault Infinite-Context KV CUDA library."""
    global _LIB_INFKV
    if _LIB_INFKV is None:
        p = os.environ.get("WARPBIT_INFKV_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_infkv.so", "libwarpinf_f2_kv.so")
        lib = ctypes.CDLL(str(so_path))
        lib.warpinf_set_vault_keys.argtypes = [ctypes.c_uint32] * 4
        lib.launch_warpinf_compress_pages_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_warpinf_build_envelope_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_warpinf_score_pages_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        if hasattr(lib, "launch_warpinf_score_pages_per_hq_fp16"):
            lib.launch_warpinf_score_pages_per_hq_fp16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
            ]
        lib.launch_warpinf_fused_decode_attn_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _LIB_INFKV = lib
    return _LIB_INFKV


def get_v08_lib() -> ctypes.CDLL:
    """Load the WarpBit v0.8 Zero-Data Outlier Guard fused residual CUDA/HIP library."""
    global _LIB_V08
    if _LIB_V08 is None:
        p = os.environ.get("WARPBIT_V08_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_v08.so", "libv08_outlier_guard.so")
        lib = ctypes.CDLL(str(so_path))
        if hasattr(lib, "launch_v08_copy_and_mask_u16"):
            lib.launch_v08_copy_and_mask_u16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        for sym in ("launch_v08_outlier_residual_fp16", "launch_v08_outlier_residual_bf16"):
            getattr(lib, sym).argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        for sym in ("launch_v08_moe_outlier_residual_fp16", "launch_v08_moe_outlier_residual_bf16"):
            getattr(lib, sym).argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        _LIB_V08 = lib
    return _LIB_V08


def get_nemotron_lib() -> ctypes.CDLL:
    """Load WarpBit v0.9 fused Nemotron-H (Mamba-2 + NoPE GQA + H4 MoE) CUDA/HIP library."""
    global _LIB_NEMOTRON
    if _LIB_NEMOTRON is None:
        p = os.environ.get("WARPBIT_NEMOTRON_LIB", "").strip()
        so_path = Path(p) if p else _resolve_so("libwarpbit_nemotron.so", "libnemotron_fast.so")
        lib = ctypes.CDLL(str(so_path))
        lib.launch_mamba2_step_fused_bf16.argtypes = (
            [ctypes.c_void_p] * 12
            + [ctypes.c_int] * 4
            + [ctypes.c_float] * 3
            + [ctypes.c_void_p]
        )
        lib.launch_gqa_nope_decode_b1_bf16.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.c_int] * 4
            + [ctypes.c_float, ctypes.c_void_p]
        )
        lib.launch_h4_moe_b1_fp16.argtypes = (
            [ctypes.c_void_p] * 5
            + [ctypes.c_int] * 4
            + [ctypes.c_void_p]
        )
        lib.launch_relu2_pad_fp16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_rmsnorm_bf16_dual.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.launch_add_residual_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_moe_weighted_add_shared_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_relu2_bf16_inplace.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.launch_nemotron_router_topk_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
        ]
        _LIB_NEMOTRON = lib
    return _LIB_NEMOTRON
