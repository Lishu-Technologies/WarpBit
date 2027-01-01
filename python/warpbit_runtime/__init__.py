# SPDX-License-Identifier: Apache-2.0
"""WarpBit lightweight consumer runtime loader, GGUF binder, and verification package."""

from .adapters import GGUFHeaderSummary, create_torch_linear_module, inspect_gguf_header
from .gguf_loader import (
    GGML_TYPE_SPECS,
    GGUFTensorEntry,
    ParsedGGUF,
    load_embedded_codebooks,
    load_gguf_tensors_for_runtime,
    parse_gguf_v3,
    repack_g32_aos_to_soa,
)
from .loader import (
    SUPPORTED_ARCHES,
    WINDOWS_ARCH_DLLS,
    ConsumerRuntime,
    DeviceInfo,
    Telemetry,
    TuneResult,
    WbDtype,
    WbStatus,
    WbTier,
    detect_gpu_arch,
    expected_library_filename,
    resolve_native_library,
)

__all__ = [
    "GGML_TYPE_SPECS",
    "SUPPORTED_ARCHES",
    "WINDOWS_ARCH_DLLS",
    "ConsumerRuntime",
    "DeviceInfo",
    "GGUFHeaderSummary",
    "GGUFTensorEntry",
    "ParsedGGUF",
    "Telemetry",
    "TuneResult",
    "WbDtype",
    "WbStatus",
    "WbTier",
    "create_torch_linear_module",
    "detect_gpu_arch",
    "expected_library_filename",
    "inspect_gguf_header",
    "load_embedded_codebooks",
    "load_gguf_tensors_for_runtime",
    "parse_gguf_v3",
    "repack_g32_aos_to_soa",
    "resolve_native_library",
]

__version__ = "1.0.0"
