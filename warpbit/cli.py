"""Command-line interface for WarpBit (build, doctor, backends, models, pull, serve, smoke)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from warpbit import __version__
from warpbit.backends import get_backend, list_backends
from warpbit.catalog import default_cache_dir, list_catalog, pull_model, resolve_model_spec
from warpbit.kernels import find_lib_dir
from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch


def _with_plugin_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    pkg_dir = str(Path(__file__).resolve().parent)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_dir}{os.pathsep}{prev}" if prev else pkg_dir
    if extra:
        env.update(extra)
    return env


def _resolve_local_or_cached(model_spec: str, *, auto_pull: bool = False, source: str = "auto") -> str:
    p = Path(model_spec)
    if p.is_dir():
        return str(p.resolve())
    entry = resolve_model_spec(model_spec)
    if entry is not None:
        cached = default_cache_dir() / entry.repo_name
        if cached.is_dir() and any(cached.iterdir()):
            return str(cached.resolve())
        if auto_pull:
            print(f"[WarpBit CLI] Pulling '{entry.alias}' ({entry.repo_name}) from source={source} ...")
            return str(pull_model(entry.alias, source=source))
        return entry.hf_repo
    if auto_pull:
        return str(pull_model(model_spec, source=source))
    return model_spec


def cmd_build(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    is_hip = False
    try:
        import torch
        is_hip = getattr(torch.version, "hip", None) is not None
    except Exception:
        pass
    build_sh = repo_root / "csrc" / ("build_hip.sh" if is_hip else "build.sh")
    if not build_sh.exists():
        print(f"ERROR: build script not found at {build_sh}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    if args.arch:
        if is_hip:
            env["ROCM_ARCH"] = args.arch
        else:
            env["CUDA_ARCH"] = args.arch
    return subprocess.call(["bash", str(build_sh)], env=env)


def cmd_backends(args: argparse.Namespace) -> int:
    rows = list_backends()
    active = get_backend().capabilities.name
    if args.json:
        print(json.dumps({"active_backend": active, "backends": rows}, indent=2))
        return 0
    print(f"Active WarpBit backend : {active}")
    print(f"{'NAME':<14} {'PRIO':>4} {'AVAIL':<6} {'VENDOR':<18} {'DEVICE / NOTES'}")
    print("-" * 82)
    for r in rows:
        mark = "*" if r["name"] == active else " "
        cap = r["capabilities"]
        print(
            f"{mark}{r['name']:<13} {r['priority']:>4} {str(r['available']):<6} "
            f"{cap.get('vendor', ''):<18} {r['device']}"
        )
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    entries = list_catalog(args.category)
    if args.json:
        print(json.dumps([e.to_dict() for e in entries], indent=2))
        return 0
    print(f"WarpBit Official Checkpoint Catalog ({len(entries)} models, category={args.category}):")
    print(f"{'ALIAS':<18} {'CAT':<9} {'TRACK':<14} {'EFF.RATE':<10} {'VRAM':<6} {'WEIGHTS':<22} {'SUMMARY'}")
    print("-" * 116)
    for e in entries:
        print(
            f"{e.alias:<18} {e.category:<9} {e.track:<14} {e.eff_bitrate:<10} "
            f"{str(e.min_vram_gb)+'G':<6} {e.weights_gib:<22} {e.summary}"
        )
    print("\nQuick pull: `warpbit pull <alias> --source ms` (ModelScope) or `--source hf` (HuggingFace)")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    try:
        out = pull_model(args.model, source=args.source, local_dir=args.dir or None)
    except Exception as exc:
        print(f"[WarpBit pull] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[WarpBit pull] Ready at: {out}")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    import torch

    be = get_backend()
    print(f"WarpBit version : {__version__}")
    print(f"Active backend  : {be.capabilities.name} ({be.device_summary()})")
    print(f"Python          : {sys.version.split()[0]}")
    print(f"PyTorch         : {torch.__version__}")
    is_hip = getattr(torch.version, "hip", None) is not None
    print(f"GPU runtime     : {'ROCm/HIP ' + str(torch.version.hip) if is_hip else ('CUDA ' + str(torch.version.cuda))}")
    print(f"GPU available   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU 0           : {torch.cuda.get_device_name(0)} (cc={cc[0]}.{cc[1]}, {mem:.2f} GiB)")
    try:
        import vllm
        print(f"vLLM            : {vllm.__version__}")
    except ImportError:
        print("vLLM            : NOT INSTALLED (pip install vllm)")
    lib_dir = find_lib_dir()
    print(f"Kernel lib dir  : {lib_dir}")
    for name in (
        "libwarpbit_h4.so",
        "libwarpbit_t25.so",
        "libwarpbit_t25_1024s.so",
        "libwarpbit_zc.so",
        "libwarpbit_256s.so",
        "libwarpbit_infkv.so",
        "libwarpbit_ep.so",
    ):
        p = lib_dir / name
        status = f"OK ({p.stat().st_size / 1024:.0f} KB)" if p.exists() else "MISSING (run `warpbit build`)"
        print(f"  - {name:<24}: {status}")
    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    print("WarpBit v0.6 / v0.7 Native Sources:")
    for name in ("f2_fastreg_v3.cu", "polyglot_f2_kernels.cu", "warpinf_f2_kv.cu", "warpbit_universal_ep.cu"):
        p = csrc_dir / name
        print(f"  - {name:<24}: {'READY' if p.exists() else 'MISSING'}")
    return 0


def cmd_v6_verify(_args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    test_py = repo_root / "tests" / "verify_warpbit_v6.py"
    if not test_py.exists():
        print(f"ERROR: v6 verification script not found at {test_py}", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, str(test_py)])


def cmd_serve(args: argparse.Namespace) -> int:
    resolved = _resolve_local_or_cached(args.model, auto_pull=args.auto_pull, source=args.source)
    fmt = detect_checkpoint_format(resolved)
    print(f"[WarpBit CLI] Serving '{resolved}' (detected format: {fmt or 'standard vLLM / hub id'})")
    cmd = ["vllm", "serve", resolved, *args.vllm_args]
    return subprocess.call(cmd, env=_with_plugin_env())


def cmd_smoke(args: argparse.Namespace) -> int:
    resolved = _resolve_local_or_cached(args.model, auto_pull=False)
    fmt = detect_checkpoint_format(resolved)
    if fmt is None:
        print(f"[WarpBit smoke] Note: '{resolved}' not detected as H4/T2.5, running standard vLLM.")
    else:
        print(f"[WarpBit smoke] Detected WarpBit '{fmt.upper()}' checkpoint at {resolved}")

    if os.environ.get("_WARPBIT_SMOKE_CHILD") != "1":
        env = _with_plugin_env({"_WARPBIT_SMOKE_CHILD": "1"})
        return subprocess.call([sys.executable, "-m", "warpbit.cli", *sys.argv[1:]], env=env)

    install_vllm_patch()
    from vllm import LLM, SamplingParams

    max_seqs = 1 if fmt in ("t25", "t25_1024s", "v6_f2") else args.max_num_seqs
    gpu_util = 0.95 if fmt in ("t25", "t25_1024s", "v6_f2") else args.gpu_memory_utilization
    kwargs = dict(
        model=resolved,
        dtype="half",
        max_model_len=args.max_model_len,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=512 if fmt in ("t25", "t25_1024s", "v6_f2") else args.max_model_len,
        gpu_memory_utilization=gpu_util,
        language_model_only=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    if fmt in ("t25", "v6_f2"):
        kwargs["max_num_batched_tokens"] = 512

    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    print(f"[WarpBit smoke] Engine ready in {time.perf_counter() - t0:.2f}s", flush=True)

    prompts = [
        "Write a clean Python function implementing QuickSort:\n```python\n",
        "The capital of France is",
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t_gen = time.perf_counter()
    outputs = llm.generate(prompts[:1] if fmt == "t25" else prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t_gen
    total_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    for o in outputs:
        print("\n=== PROMPT ===\n" + o.prompt)
        print("=== OUTPUT ===\n" + o.outputs[0].text.strip())
    print(f"\n[WarpBit smoke] Generated {total_toks} tokens in {dt:.2f}s ({total_toks / max(dt, 1e-6):.2f} tok/s)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="warpbit", description="WarpBit v0.7 Ultra-Low-Bit Inference Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile WarpBit CUDA or AMD ROCm/HIP kernels for the local GPU")
    p_build.add_argument("--arch", default="", help="Target arch (e.g. sm_86, sm_120, gfx1100, gfx936). Auto-detected if omitted.")
    p_build.set_defaults(func=cmd_build)

    p_doc = sub.add_parser("doctor", help="Check GPU, active backend, PyTorch, vLLM, and compiled WarpBit kernels")
    p_doc.set_defaults(func=cmd_doctor)

    p_be = sub.add_parser("backends", help="List built-in and third-party hardware backends (`warpbit.backends` plugins)")
    p_be.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_be.set_defaults(func=cmd_backends)

    p_mod = sub.add_parser("models", help="List all 29 official WarpBit checkpoints with aliases and VRAM requirements")
    p_mod.add_argument("--category", default="all", choices=["all", "flagship", "llm", "omni", "image", "video"])
    p_mod.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_mod.set_defaults(func=cmd_models)

    p_pull = sub.add_parser("pull", help="Download a WarpBit checkpoint from ModelScope (ms) or HuggingFace (hf)")
    p_pull.add_argument("model", help="Catalog alias (e.g. qwen3.8-27b, glm5.3-v0.7) or HF/MS repo ID")
    p_pull.add_argument("--source", default="auto", choices=["auto", "ms", "hf"], help="Download mirror (default: auto)")
    p_pull.add_argument("--dir", default="", help="Optional custom output directory")
    p_pull.set_defaults(func=cmd_pull)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible vLLM API server (supports aliases, Dify/LangChain/OpenWebUI)")
    p_serve.add_argument("model", help="Catalog alias, local checkpoint path, or HF repo ID")
    p_serve.add_argument("--auto-pull", action="store_true", help="Auto-download checkpoint if alias is not yet cached locally")
    p_serve.add_argument("--source", default="auto", choices=["auto", "ms", "hf"], help="Download mirror for --auto-pull")
    p_serve.add_argument("vllm_args", nargs=argparse.REMAINDER, help="Additional flags passed through to `vllm serve`")
    p_serve.set_defaults(func=cmd_serve)

    p_smoke = sub.add_parser("smoke", help="Run a quick end-to-end generation smoke test on a checkpoint")
    p_smoke.add_argument("model", help="Catalog alias or local checkpoint directory")
    p_smoke.add_argument("--max-model-len", type=int, default=2048)
    p_smoke.add_argument("--max-num-seqs", type=int, default=4)
    p_smoke.add_argument("--max-tokens", type=int, default=96)
    p_smoke.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p_smoke.set_defaults(func=cmd_smoke)

    p_v6 = sub.add_parser("v6-verify", help="Compile & run full GPU verification of WarpBit v6 extensions")
    p_v6.set_defaults(func=cmd_v6_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
