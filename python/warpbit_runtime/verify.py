# SPDX-License-Identifier: Apache-2.0
"""Public self-verification CLI (`warpbit-verify`) for consumer NVIDIA & AMD GPUs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .adapters import inspect_gguf_header
from .loader import ConsumerRuntime, WbDtype, WbTier, detect_gpu_arch


def _build_default_codebooks() -> tuple[List[float], List[float], List[float], List[float]]:
    cb60: List[float] = []
    cb60.extend(-1.5 + 1.0 * i for i in range(4))
    cb60.extend(-1.75 + 0.5 * i for i in range(8))
    cb60.extend(-1.875 + 0.25 * i for i in range(16))
    cb60.extend(-1.9375 + 0.125 * i for i in range(32))
    cb_t20 = [0.1 + 0.001 * float(i % 1024) for i in range(1024 * 4)]
    cb_t3b2 = [0.1 + 0.001 * float(i % 1024) for i in range(1024 * 2)]
    rlut16 = [0.1 + 0.06 * float(i) for i in range(16)]
    return cb60, cb_t20, cb_t3b2, rlut16


def run_verification(
    lib_path: Optional[str] = None,
    arch: Optional[str] = None,
    model_path: Optional[str] = None,
    check_bandwidth: bool = False,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "detected_arch": arch or detect_gpu_arch(),
        "verdict": "UNVERIFIED",
    }

    if model_path:
        header = inspect_gguf_header(model_path)
        report["gguf_header"] = asdict(header)

    with ConsumerRuntime(lib_path=lib_path, arch=arch) as rt:
        selftest_rc = rt.selftest()
        info = rt.device_info()
        cb60, cb_t20, cb_t3b2, rlut16 = _build_default_codebooks()
        rt.set_codebooks(cb60)
        rt.set_trellis_codebooks(cb_t20, cb_t3b2, rlut16)

        report["library_path"] = str(rt.lib_path)
        report["selftest_rc"] = selftest_rc
        report["device"] = asdict(info)

        if check_bandwidth:
            stream_gbps = rt.measure_stream_gbps()
            primary_dt = WbDtype.BF16 if info.has_bf16 else WbDtype.FP16
            benchmarks: Dict[str, Any] = {}
            for label, fn_name, tier, n, k in (
                ("deq_g32_H4_13824x5120", "autotune_dequant_g32", WbTier.H4, 13824, 5120),
                ("deq_g32_H8_13824x5120", "autotune_dequant_g32", WbTier.H8, 13824, 5120),
                ("deq_tr_T20_13824x5120", "autotune_dequant_trellis", WbTier.T20, 13824, 5120),
                ("deq_tr_T3B2_13824x5120", "autotune_dequant_trellis", WbTier.T3B2, 13824, 5120),
                ("gemv_g32_H8_15360x5120", "autotune_gemv_g32", WbTier.H8, 15360, 5120),
            ):
                res = getattr(rt, fn_name)(primary_dt, tier, n, k)
                benchmarks[label] = asdict(res)
            report["stream_gbps"] = round(stream_gbps, 2)
            report["benchmarks"] = benchmarks

        tel = rt.telemetry()
        report["telemetry"] = asdict(tel)
        if tel.fallback_launches != 0 or tel.hot_path_mallocs != 0:
            raise RuntimeError(
                f"Runtime integrity violation: fallback_launches={tel.fallback_launches}, "
                f"hot_path_mallocs={tel.hot_path_mallocs}"
            )
        report["verdict"] = "SUPPORTED"

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warpbit-verify",
        description="Verify WarpBit native GPU runtime parity, telemetry, bandwidth, and GGUF metadata.",
    )
    parser.add_argument("--lib", default=None, help="Explicit path to libwarpbit_consumer_<arch>.so")
    parser.add_argument("--arch", default=None, help="Override GPU arch (e.g. sm_86, sm_89, sm_120, gfx1100, gfx1201)")
    parser.add_argument("--model", default=None, help="Optional local .gguf file to inspect header metadata")
    parser.add_argument("--check-bandwidth", action="store_true", help="Run STREAM & roofline bandwidth benchmarks")
    parser.add_argument("--json", dest="json_out", default=None, help="Write JSON verification report to this file")
    args = parser.parse_args(argv)

    if args.model and not args.lib and not args.check_bandwidth and not detect_gpu_arch():
        header = inspect_gguf_header(args.model)
        payload: Dict[str, Any] = {"gguf_header": asdict(header), "verdict": "HEADER_ONLY"}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    report = run_verification(
        lib_path=args.lib,
        arch=args.arch,
        model_path=args.model,
        check_bandwidth=args.check_bandwidth,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
