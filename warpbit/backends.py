"""WarpBit Hardware Backend Plugin Registry (`warpbit.backends`).

Provides a clean, vLLM-style plugin ABI so third-party hardware vendors and commercial
extension packages (e.g. `warpbit-ascend`, `warpbit-dcu-pro`, `warpbit-maca`,
`warpbit-corex`, `warpbit-musa`) can register native low-bit kernels without modifying
a single line of WarpBit open-source core.

External packages register via standard Python entry points in `pyproject.toml`:

    [project.entry-points."warpbit.backends"]
    my_accelerator = "my_pkg.backend:create_backend"

Users can override auto-selection with `WARPBIT_BACKEND=<name>` or `get_backend("<name>")`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from importlib.metadata import entry_points
import os
from pathlib import Path
from typing import Callable

import torch


ENTRYPOINT_GROUP = "warpbit.backends"


@dataclass(frozen=True)
class BackendCapabilities:
    """Structured capability descriptor exposed by every WarpBit backend."""

    name: str
    vendor: str
    device_type: str
    supports_h4: bool = False
    supports_256s: bool = False
    supports_1024s: bool = False
    supports_v7_ep: bool = False
    supports_warpinf: bool = False
    is_commercial: bool = False
    version: str = "0.7.1"
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class WarpBitBackend(ABC):
    """Abstract base class for built-in and third-party WarpBit hardware backends."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return static capability metadata for this backend."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the target hardware and runtime libraries are available locally."""

    def device_summary(self) -> str:
        """Human-readable local hardware summary for `warpbit doctor` / `warpbit backends`."""
        return self.capabilities.device_type

    def load_ep_library(self, lib_dir: Path | None = None):
        """Optional hook returning a loaded ctypes handle for `v7_ep` kernels."""
        return None


class CudaBackend(WarpBitBackend):
    """Built-in open-source NVIDIA CUDA backend (`sm_80`–`sm_120`)."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cuda",
            vendor="NVIDIA",
            device_type="cuda",
            supports_h4=True,
            supports_256s=True,
            supports_1024s=True,
            supports_v7_ep=True,
            supports_warpinf=True,
            is_commercial=False,
            notes="Open-source AGPL-3.0 native CUDA kernels (`csrc/build.sh`)",
        )

    def is_available(self) -> bool:
        return torch.cuda.is_available() and getattr(torch.version, "hip", None) is None

    def device_summary(self) -> str:
        if not self.is_available():
            return "unavailable"
        cc = torch.cuda.get_device_capability(0)
        mem_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"{torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}, {mem_gib:.2f} GiB)"


class RocmHipBackend(WarpBitBackend):
    """Built-in open-source AMD ROCm / Hygon DCU HIP backend (`gfx1100`, `gfx1201`, `gfx936`)."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="rocm_hip",
            vendor="AMD / Hygon DCU",
            device_type="cuda",
            supports_h4=True,
            supports_256s=True,
            supports_1024s=True,
            supports_v7_ep=True,
            supports_warpinf=True,
            is_commercial=False,
            notes="Open-source AGPL-3.0 single-source HIP kernels (`csrc/build_hip.sh`)",
        )

    def is_available(self) -> bool:
        return torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None

    def device_summary(self) -> str:
        if not self.is_available():
            return "unavailable"
        props = torch.cuda.get_device_properties(0)
        gcn = getattr(props, "gcnArchName", "gfx")
        mem_gib = props.total_memory / (1024 ** 3)
        return f"{torch.cuda.get_device_name(0)} ({gcn}, {mem_gib:.2f} GiB, HIP {torch.version.hip})"


class CpuReferenceBackend(WarpBitBackend):
    """Built-in pure-PyTorch CPU reference backend for development, CI, and EP logic verification."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="cpu_ref",
            vendor="Generic CPU",
            device_type="cpu",
            supports_h4=False,
            supports_256s=False,
            supports_1024s=False,
            supports_v7_ep=True,
            supports_warpinf=True,
            is_commercial=False,
            notes="Pure-PyTorch reference fallback for CPU testing and EP scheduler verification",
        )

    def is_available(self) -> bool:
        return True

    def device_summary(self) -> str:
        return f"CPU ({os.cpu_count() or 1} logical cores, PyTorch {torch.__version__})"


BackendFactory = Callable[[], WarpBitBackend]
_REGISTRY: dict[str, tuple[int, BackendFactory]] = {}
_ENTRYPOINTS_LOADED = False


def register_backend(
    name: str,
    factory: BackendFactory,
    *,
    priority: int = 50,
    overwrite: bool = False,
) -> None:
    """Register a WarpBit hardware backend factory under `name`.

    Higher `priority` wins during automatic selection when multiple backends report `is_available()`.
    """
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must be a non-empty string.")
    if key in _REGISTRY and not overwrite:
        raise ValueError(f"Backend '{key}' is already registered (pass overwrite=True to replace).")
    _REGISTRY[key] = (int(priority), factory)


def unregister_backend(name: str) -> None:
    """Remove a registered backend (primarily useful in unit tests)."""
    _REGISTRY.pop(name.strip().lower(), None)


def _register_builtins() -> None:
    if "cuda" not in _REGISTRY:
        register_backend("cuda", CudaBackend, priority=100, overwrite=True)
    if "rocm_hip" not in _REGISTRY:
        register_backend("rocm_hip", RocmHipBackend, priority=95, overwrite=True)
    if "cpu_ref" not in _REGISTRY:
        register_backend("cpu_ref", CpuReferenceBackend, priority=10, overwrite=True)


def discover_entrypoint_backends(force: bool = False) -> list[str]:
    """Load external backends published under the `warpbit.backends` Python entry-point group."""
    global _ENTRYPOINTS_LOADED
    _register_builtins()
    if _ENTRYPOINTS_LOADED and not force:
        return []
    loaded: list[str] = []
    try:
        eps = entry_points(group=ENTRYPOINT_GROUP)
    except TypeError:
        eps = entry_points().get(ENTRYPOINT_GROUP, [])
    for ep in eps:
        try:
            obj = ep.load()
            factory = obj if callable(obj) else (lambda o=obj: o)
            register_backend(ep.name, factory, priority=120, overwrite=True)
            loaded.append(ep.name)
        except Exception:
            continue
    _ENTRYPOINTS_LOADED = True
    return loaded


def list_backends() -> list[dict]:
    """Return all registered backends sorted by descending priority with live availability."""
    discover_entrypoint_backends()
    rows: list[dict] = []
    for name, (prio, factory) in sorted(_REGISTRY.items(), key=lambda kv: (-kv[1][0], kv[0])):
        try:
            be = factory()
            avail = bool(be.is_available())
            cap = be.capabilities.to_dict()
            summary = be.device_summary()
        except Exception as exc:
            avail = False
            cap = {"name": name, "vendor": "unknown", "device_type": "unknown", "notes": f"init error: {exc}"}
            summary = f"error: {exc}"
        rows.append({
            "name": name,
            "priority": prio,
            "available": avail,
            "device": summary,
            "capabilities": cap,
        })
    return rows


def get_backend(preferred: str | None = None) -> WarpBitBackend:
    """Resolve the active WarpBit hardware backend.

    Selection order:
      1. Explicit `preferred` argument (raises KeyError if unknown).
      2. `WARPBIT_BACKEND` environment variable if set.
      3. Highest-priority registered backend where `is_available()` returns True.
    """
    discover_entrypoint_backends()
    choice = (preferred or os.environ.get("WARPBIT_BACKEND", "")).strip().lower()
    if choice:
        if choice not in _REGISTRY:
            raise KeyError(f"Unknown WarpBit backend '{choice}'. Available: {sorted(_REGISTRY.keys())}")
        return _REGISTRY[choice][1]()

    for _, (_, factory) in sorted(_REGISTRY.items(), key=lambda kv: (-kv[1][0], kv[0])):
        be = factory()
        if be.is_available():
            return be
    return CpuReferenceBackend()
