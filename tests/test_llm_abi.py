# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v1.1.0 LLM opaque C-ABI bindings & CLI entrypoints (CPU-safe)."""

from __future__ import annotations

from pathlib import Path

from warpbit_runtime.chat_cli import _format_chat_prompt
from warpbit_runtime.loader import RELEASE_BASE_URL


def test_v111_release_url_and_abi_header():
    assert "v1.1.1" in RELEASE_BASE_URL
    hdr = (Path(__file__).resolve().parents[1] / "csrc" / "include" / "warpbit_abi.h").read_text(encoding="utf-8")
    for sym in (
        "wb_c_ctx_set_default_rlut16",
        "wb_c_ctx_set_codebook_h6",
        "wb_c_weight_create",
        "wb_c_weight_destroy",
        "wb_c_weight_linear",
        "wb_c_moe_create",
        "wb_c_moe_destroy",
        "wb_c_moe_forward",
        "wb_c_table_create",
        "wb_c_table_destroy",
        "wb_c_table_lookup_f32",
        "wb_c_causal_conv1d_fn",
        "wb_c_causal_conv1d_update",
        "wb_c_gdn_forward",
        "wb_c_llm_selftest",
    ):
        assert sym in hdr, f"Missing {sym} in warpbit_abi.h"


def test_chat_prompt_fallback_formatting():
    class _DummyTok:
        pass

    class _DummyLLM:
        tokenizer = _DummyTok()

    out = _format_chat_prompt(_DummyLLM(), [{"role": "user", "content": "hello"}])  # type: ignore[arg-type]
    assert "user: hello" in out and out.endswith("assistant:")


def test_opaque_mmap_table_exposes_cpu_weight_device():
    import torch
    from warpbit_runtime.llm import OpaqueMmapTable

    tbl = OpaqueMmapTable(0, None, torch.bfloat16, None, None)  # type: ignore[arg-type]
    assert hasattr(tbl, "weight")
    assert tbl.weight.device.type == "cpu"
