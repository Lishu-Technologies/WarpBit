"""Pure-CPU unit tests for WarpBit v0.7.1 backend plugin ABI, catalog resolver, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from warpbit.backends import (
    BackendCapabilities,
    WarpBitBackend,
    get_backend,
    list_backends,
    register_backend,
    unregister_backend,
)
from warpbit.catalog import CATALOG, list_catalog, resolve_model_spec


class _DummyNpuBackend(WarpBitBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="dummy_npu",
            vendor="TestVendor",
            device_type="npu",
            supports_h4=True,
            supports_v7_ep=True,
            is_commercial=True,
            version="0.1.0",
        )

    def is_available(self) -> bool:
        return True

    def device_summary(self) -> str:
        return "DummyNPU-64G"


def test_builtin_backends_registered_and_discoverable():
    rows = list_backends()
    names = {r["name"] for r in rows}
    assert {"cuda", "rocm_hip", "cpu_ref"}.issubset(names)
    be = get_backend("cpu_ref")
    assert be.capabilities.name == "cpu_ref"
    assert be.is_available() is True


def test_third_party_backend_plugin_registration_and_env_override(monkeypatch):
    try:
        register_backend("dummy_npu", _DummyNpuBackend, priority=150, overwrite=True)
        # Highest priority available backend wins automatically
        auto_be = get_backend()
        assert auto_be.capabilities.name == "dummy_npu"
        assert auto_be.capabilities.vendor == "TestVendor"

        # Explicit WARPBIT_BACKEND override selects cpu_ref
        monkeypatch.setenv("WARPBIT_BACKEND", "cpu_ref")
        assert get_backend().capabilities.name == "cpu_ref"

        # Duplicate registration without overwrite raises ValueError
        with pytest.raises(ValueError):
            register_backend("dummy_npu", _DummyNpuBackend, priority=150, overwrite=False)
    finally:
        unregister_backend("dummy_npu")


def test_unknown_backend_raises_key_error():
    with pytest.raises(KeyError):
        get_backend("nonexistent_silicon_xyz")


def test_catalog_integrity_and_resolution():
    assert len(CATALOG) == 31
    aliases = [m.alias for m in CATALOG]
    repos = [m.repo_name for m in CATALOG]
    assert len(set(aliases)) == 31
    assert len(set(repos)) == 31

    assert len(list_catalog("flagship")) == 5
    assert len(list_catalog("llm")) == 9
    assert len(list_catalog("omni")) == 1
    assert len(list_catalog("image")) == 6
    assert len(list_catalog("video")) == 10

    n12 = resolve_model_spec("nemotron-30b-t2.5")
    n24 = resolve_model_spec("nemotron-30b-h4")
    assert n12 is not None and n12.min_vram_gb == 12
    assert n24 is not None and n24.min_vram_gb == 24

    e1 = resolve_model_spec("qwen3.8-27b")
    e2 = resolve_model_spec("Jugan1996/Qwen3.8-27B-WarpBit-v6")
    e3 = resolve_model_spec("jugan96/Qwen3.8-27B-WarpBit-v6")
    assert e1 is not None and e1 == e2 == e3
    assert e1.hf_repo == "Jugan1996/Qwen3.8-27B-WarpBit-v6"
    assert e1.ms_repo == "jugan96/Qwen3.8-27B-WarpBit-v6"

    ds = resolve_model_spec("deepseek-v4.1")
    assert ds is not None and ds.min_vram_gb >= 160


def test_cli_models_and_backends_json():
    repo_root = Path(__file__).resolve().parents[2]
    env = {"PYTHONPATH": str(repo_root)}
    res_m = subprocess.run(
        [sys.executable, "-m", "warpbit.cli", "models", "--category", "flagship", "--json"],
        capture_output=True, text=True, check=True, env={**subprocess.os.environ, **env},
    )
    items = json.loads(res_m.stdout)
    assert len(items) == 5
    assert any(x["alias"] == "glm5.3-v0.7" for x in items)

    res_b = subprocess.run(
        [sys.executable, "-m", "warpbit.cli", "backends", "--json"],
        capture_output=True, text=True, check=True, env={**subprocess.os.environ, **env},
    )
    b_data = json.loads(res_b.stdout)
    assert "active_backend" in b_data
    assert len(b_data["backends"]) >= 3


def test_cli_doctor_json_and_vram_recommendations():
    from warpbit.cli import _recommend_models_for_vram

    recs_12g = _recommend_models_for_vram(12.0, limit=10)
    assert len(recs_12g) >= 3
    assert all(r["min_vram_gb"] <= 12.5 for r in recs_12g)
    assert _recommend_models_for_vram(None) == []

    repo_root = Path(__file__).resolve().parents[2]
    env = {**subprocess.os.environ, "PYTHONPATH": str(repo_root)}
    res = subprocess.run(
        [sys.executable, "-m", "warpbit.cli", "doctor", "--json"],
        capture_output=True, text=True, check=True, env=env,
    )
    doc = json.loads(res.stdout)
    import warpbit
    assert doc["warpbit_version"] == warpbit.__version__
    assert "active_backend" in doc
    assert "kernels" in doc and "libwarpbit_ep.so" in doc["kernels"] and "libwarpbit_v08.so" in doc["kernels"]
    assert "recommended_models" in doc


def test_cli_serve_print_cmd_and_run_dry_run():
    repo_root = Path(__file__).resolve().parents[2]
    env = {**subprocess.os.environ, "PYTHONPATH": str(repo_root)}

    res_s = subprocess.run(
        [
            sys.executable, "-m", "warpbit.cli", "serve", "qwen3.8-27b",
            "--port", "8123", "--served-model-name", "wb-27b", "--api-key", "demo",
            "--tensor-parallel-size", "2", "--print-cmd",
        ],
        capture_output=True, text=True, check=True, env=env,
    )
    s_data = json.loads(res_s.stdout)
    assert s_data["openai_base_url"] == "http://127.0.0.1:8123/v1"
    assert s_data["served_model_name"] == "wb-27b"
    assert "--port" in s_data["command"] and "8123" in s_data["command"]
    assert "--api-key" in s_data["command"] and "demo" in s_data["command"]
    assert "--tensor-parallel-size" in s_data["command"] and "2" in s_data["command"]
    assert "--trust-remote-code" in s_data["command"]

    # Test stdin piping with `warpbit run --dry-run`
    res_r = subprocess.run(
        [sys.executable, "-m", "warpbit.cli", "run", "qwen3.8-27b", "--system", "Be brief.", "--dry-run"],
        input="Hello WarpBit\n",
        capture_output=True, text=True, check=True, env=env,
    )
    r_data = json.loads(res_r.stdout)
    assert r_data["prompt_chars"] == len("Be brief.\n\nHello WarpBit")
    assert r_data["max_tokens"] == 256
