# SPDX-License-Identifier: Apache-2.0
"""WarpBit lightweight consumer runtime loader and verification package."""

from .adapters import GGUFHeaderSummary, inspect_gguf_header
from .loader import (
    SUPPORTED_ARCHES,
    ConsumerRuntime,
    DeviceInfo,
    Telemetry,
    TuneResult,
    WbDtype,
    WbStatus,
    WbTier,
    detect_gpu_arch,
    resolve_native_library,
)

__all__ = [
    "SUPPORTED_ARCHES",
    "ConsumerRuntime",
    "DeviceInfo",
    "GGUFHeaderSummary",
    "Telemetry",
    "TuneResult",
    "WbDtype",
    "WbStatus",
    "WbTier",
    "detect_gpu_arch",
    "inspect_gguf_header",
    "resolve_native_library",
]

__version__ = "1.0.0"
