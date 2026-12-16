"""Command-line interface for WarpBit (build, doctor, serve, smoke)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from warpbit import __version__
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


def cmd_doctor(_args: argparse.Namespace) -> int:
    import torch

    print(f"WarpBit version : {__version__}")
    print(f"Python          : {sys.version.split()[0]}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU 0           : {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}, {mem:.2f} GiB)")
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
    ):
        p = lib_dir / name
        status = f"OK ({p.stat().st_size / 1024:.0f} KB)" if p.exists() else "MISSING (run `warpbit build`)"
        print(f"  - {name:<24}: {status}")
    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    print("WarpBit v6 Extensions:")
    for name in ("f2_fastreg_v3.cu", "polyglot_f2_kernels.cu", "warpinf_f2_kv.cu"):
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
    fmt = detect_checkpoint_format(args.model)
    print(f"[WarpBit CLI] Serving '{args.model}' (detected format: {fmt or 'standard vLLM'})")
    cmd = ["vllm", "serve", args.model, *args.vllm_args]
    return subprocess.call(cmd, env=_with_plugin_env())


def cmd_smoke(args: argparse.Namespace) -> int:
    fmt = detect_checkpoint_format(args.model)
    if fmt is None:
        print(f"[WarpBit smoke] Note: '{args.model}' not detected as H4/T2.5, running standard vLLM.")
    else:
        print(f"[WarpBit smoke] Detected WarpBit '{fmt.upper()}' checkpoint at {args.model}")

    # Re-exec inside a subprocess with sitecustomize on PYTHONPATH so vLLM V1 worker inherits the hook
    if os.environ.get("_WARPBIT_SMOKE_CHILD") != "1":
        env = _with_plugin_env({"_WARPBIT_SMOKE_CHILD": "1"})
        return subprocess.call([sys.executable, "-m", "warpbit.cli", *sys.argv[1:]], env=env)

    install_vllm_patch()
    from vllm import LLM, SamplingParams

    max_seqs = 1 if fmt in ("t25", "t25_1024s", "v6_f2") else args.max_num_seqs
    gpu_util = 0.95 if fmt in ("t25", "t25_1024s", "v6_f2") else args.gpu_memory_utilization
    kwargs = dict(
        model=args.model,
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
    parser = argparse.ArgumentParser(prog="warpbit", description="WarpBit Ultra-Low-Bit Inference Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Compile WarpBit CUDA kernels for the local GPU")
    p_build.add_argument("--arch", default="", help="Target CUDA arch (e.g. sm_86, sm_89, sm_90). Auto-detected if omitted.")
    p_build.set_defaults(func=cmd_build)

    p_doc = sub.add_parser("doctor", help="Check GPU, PyTorch, vLLM, and compiled WarpBit kernels")
    p_doc.set_defaults(func=cmd_doctor)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible vLLM API server with WarpBit auto-loaded")
    p_serve.add_argument("model", help="Path to WarpBit v0.6 (H4 / 256S / 1024S / MoE) or legacy checkpoint directory")
    p_serve.add_argument("vllm_args", nargs=argparse.REMAINDER, help="Additional flags passed through to `vllm serve`")
    p_serve.set_defaults(func=cmd_serve)

    p_smoke = sub.add_parser("smoke", help="Run a quick end-to-end generation smoke test on a checkpoint")
    p_smoke.add_argument("model", help="Path to WarpBit v0.6 (H4 / 256S / 1024S / MoE) or legacy checkpoint directory")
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
