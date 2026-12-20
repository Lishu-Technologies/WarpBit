"""Command-line interface for WarpBit (build, doctor, backends, models, pull, run, serve, smoke)."""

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


_KERNEL_LIBS = (
    "libwarpbit_h4.so",
    "libwarpbit_t25.so",
    "libwarpbit_t25_1024s.so",
    "libwarpbit_zc.so",
    "libwarpbit_256s.so",
    "libwarpbit_infkv.so",
    "libwarpbit_ep.so",
    "libwarpbit_v08.so",
    "libwarpbit_nemotron.so",
)

_NATIVE_SOURCES = (
    "f2_fastreg_v3.cu",
    "polyglot_f2_kernels.cu",
    "warpinf_f2_kv.cu",
    "warpbit_universal_ep.cu",
    "v08_outlier_guard.cu",
    "nemotron_fast_kernels.cu",
)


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


def _recommend_models_for_vram(vram_gib: float | None, limit: int = 6) -> list[dict[str, object]]:
    if not vram_gib or vram_gib <= 0:
        return []
    fits = [e for e in list_catalog("all") if e.min_vram_gb <= vram_gib + 0.5]
    fits.sort(key=lambda e: (-e.min_vram_gb, e.category != "flagship", e.category != "llm", e.alias))
    return [
        {
            "alias": e.alias,
            "category": e.category,
            "track": e.track,
            "eff_bitrate": e.eff_bitrate,
            "min_vram_gb": e.min_vram_gb,
            "weights_gib": e.weights_gib,
        }
        for e in fits[:limit]
    ]


def collect_doctor_report() -> dict[str, object]:
    import torch

    be = get_backend()
    is_hip = getattr(torch.version, "hip", None) is not None
    gpu_avail = bool(torch.cuda.is_available())
    gpu_count = int(torch.cuda.device_count()) if gpu_avail else 0
    gpus: list[dict[str, object]] = []
    total_vram_gib: float | None = None
    if gpu_avail:
        total_bytes = 0
        for idx in range(gpu_count):
            props = torch.cuda.get_device_properties(idx)
            cc = torch.cuda.get_device_capability(idx)
            mem_gib = round(props.total_memory / (1024 ** 3), 2)
            total_bytes += props.total_memory
            gpus.append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "compute_capability": f"{cc[0]}.{cc[1]}",
                    "vram_gib": mem_gib,
                }
            )
        total_vram_gib = round(total_bytes / (1024 ** 3), 2)

    try:
        import vllm

        vllm_ver: str | None = getattr(vllm, "__version__", "installed")
    except ImportError:
        vllm_ver = None

    lib_dir = find_lib_dir()
    kernels: dict[str, dict[str, object]] = {}
    for name in _KERNEL_LIBS:
        p = lib_dir / name
        kernels[name] = {
            "present": p.exists(),
            "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else 0.0,
        }

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    native_sources = {name: (csrc_dir / name).exists() for name in _NATIVE_SOURCES}

    return {
        "warpbit_version": __version__,
        "active_backend": be.capabilities.name,
        "backend_device": be.device_summary(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "gpu_runtime": f"ROCm/HIP {torch.version.hip}" if is_hip else f"CUDA {torch.version.cuda}",
        "gpu_available": gpu_avail,
        "gpu_count": gpu_count,
        "total_vram_gib": total_vram_gib,
        "gpus": gpus,
        "vllm": vllm_ver,
        "kernel_lib_dir": str(lib_dir),
        "kernels": kernels,
        "native_sources": native_sources,
        "recommended_models": _recommend_models_for_vram(total_vram_gib),
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report()
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
        return 0

    print(f"WarpBit version : {report['warpbit_version']}")
    print(f"Active backend  : {report['active_backend']} ({report['backend_device']})")
    print(f"Python          : {report['python']}")
    print(f"PyTorch         : {report['pytorch']}")
    print(f"GPU runtime     : {report['gpu_runtime']}")
    print(f"GPU available   : {report['gpu_available']} (count={report['gpu_count']})")
    for g in report["gpus"]:  # type: ignore[union-attr]
        print(f"GPU {g['index']}           : {g['name']} (cc={g['compute_capability']}, {g['vram_gib']:.2f} GiB)")
    print(f"vLLM            : {report['vllm'] or 'NOT INSTALLED (pip install vllm)'}")
    print(f"Kernel lib dir  : {report['kernel_lib_dir']}")
    for name, info in report["kernels"].items():  # type: ignore[union-attr]
        status = f"OK ({info['size_kb']:.0f} KB)" if info["present"] else "MISSING (run `warpbit build`)"
        print(f"  - {name:<24}: {status}")
    print("WarpBit v0.6 / v0.7 Native Sources:")
    for name, ready in report["native_sources"].items():  # type: ignore[union-attr]
        print(f"  - {name:<24}: {'READY' if ready else 'MISSING'}")
    recs = report["recommended_models"]
    if recs:
        print(f"Recommended Models for {report['total_vram_gib']:.1f} GiB total VRAM:")
        for r in recs:  # type: ignore[union-attr]
            print(
                f"  - {r['alias']:<18} [{r['category']}] {r['eff_bitrate']} "
                f"({r['weights_gib']}, min {r['min_vram_gb']}G)"
            )
    return 0


def cmd_v6_verify(_args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    test_py = repo_root / "tests" / "verify_warpbit_v6.py"
    if not test_py.exists():
        print(f"ERROR: v6 verification script not found at {test_py}", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, str(test_py)])


def _build_serve_command(args: argparse.Namespace, resolved: str) -> list[str]:
    cmd = ["vllm", "serve", resolved]
    extra = list(args.vllm_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    def _has_flag(flag: str) -> bool:
        return any(tok == flag or tok.startswith(f"{flag}=") for tok in extra)

    if args.host and not _has_flag("--host"):
        cmd.extend(["--host", args.host])
    if args.port and not _has_flag("--port"):
        cmd.extend(["--port", str(args.port)])
    if args.served_model_name and not _has_flag("--served-model-name"):
        cmd.extend(["--served-model-name", args.served_model_name])
    if args.max_model_len and not _has_flag("--max-model-len"):
        cmd.extend(["--max-model-len", str(args.max_model_len)])
    if args.api_key and not _has_flag("--api-key"):
        cmd.extend(["--api-key", args.api_key])
    if not _has_flag("--trust-remote-code"):
        cmd.append("--trust-remote-code")
    cmd.extend(extra)
    return cmd


def cmd_serve(args: argparse.Namespace) -> int:
    resolved = _resolve_local_or_cached(args.model, auto_pull=args.auto_pull, source=args.source)
    fmt = detect_checkpoint_format(resolved)
    cmd = _build_serve_command(args, resolved)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    served_name = args.served_model_name or Path(resolved).name
    if args.print_cmd:
        print(
            json.dumps(
                {
                    "resolved_model": resolved,
                    "detected_format": fmt or "standard_vllm",
                    "openai_base_url": f"http://{display_host}:{args.port}/v1",
                    "served_model_name": served_name,
                    "command": cmd,
                },
                indent=2,
            )
        )
        return 0
    print(f"[WarpBit CLI] Serving '{resolved}' (detected format: {fmt or 'standard vLLM / hub id'})")
    print(f"[WarpBit CLI] OpenAI API endpoint : http://{display_host}:{args.port}/v1 (model={served_name})")
    print(
        f"[WarpBit CLI] Quick curl test     : curl http://{display_host}:{args.port}/v1/chat/completions "
        f'-H "Content-Type: application/json" '
        f'-d \'{{"model":"{served_name}","messages":[{{"role":"user","content":"Hello"}}]}}\''
    )
    return subprocess.call(cmd, env=_with_plugin_env())


def cmd_run(args: argparse.Namespace) -> int:
    prompt_text = args.prompt
    if not prompt_text and not sys.stdin.isatty():
        prompt_text = sys.stdin.read().strip()
    if not prompt_text:
        print("ERROR: provide a prompt argument or pipe text via stdin.", file=sys.stderr)
        return 2

    resolved = _resolve_local_or_cached(
        args.model, auto_pull=args.auto_pull and not args.dry_run, source=args.source
    )
    fmt = detect_checkpoint_format(resolved)
    full_prompt = f"{args.system}\n\n{prompt_text}" if args.system else prompt_text
    if args.dry_run:
        print(
            json.dumps(
                {
                    "resolved_model": resolved,
                    "detected_format": fmt or "standard_vllm",
                    "prompt_chars": len(full_prompt),
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "max_model_len": args.max_model_len,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                },
                indent=2,
            )
        )
        return 0

    if os.environ.get("_WARPBIT_RUN_CHILD") != "1":
        env = _with_plugin_env({"_WARPBIT_RUN_CHILD": "1"})
        return subprocess.call([sys.executable, "-m", "warpbit.cli", *sys.argv[1:]], env=env)

    install_vllm_patch()
    from vllm import LLM, SamplingParams

    max_seqs = 1 if fmt in ("t25", "t25_1024s", "v6_f2") else 4
    kwargs = dict(
        model=resolved,
        dtype="half",
        max_model_len=args.max_model_len,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=512 if fmt in ("t25", "t25_1024s", "v6_f2") else args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    t_load = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t_load

    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    t_gen = time.perf_counter()
    outputs = llm.generate([full_prompt], sp, use_tqdm=False)
    gen_s = time.perf_counter() - t_gen

    out = outputs[0].outputs[0]
    text = out.text.strip()
    n_toks = len(out.token_ids)
    tps = n_toks / max(gen_s, 1e-6)

    if args.json:
        print(
            json.dumps(
                {
                    "model": resolved,
                    "detected_format": fmt or "standard_vllm",
                    "output": text,
                    "completion_tokens": n_toks,
                    "load_seconds": round(load_s, 3),
                    "generate_seconds": round(gen_s, 3),
                    "tokens_per_second": round(tps, 2),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(text)
        print(
            f"\n[WarpBit run] {n_toks} tokens in {gen_s:.2f}s ({tps:.2f} tok/s; load {load_s:.2f}s)",
            file=sys.stderr,
        )
    return 0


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

    p_doc = sub.add_parser("doctor", help="Check GPU, active backend, PyTorch, vLLM, kernels & recommended models")
    p_doc.add_argument("--json", action="store_true", help="Output machine-readable JSON for scripts & AI agents")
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

    p_run = sub.add_parser("run", help="One-shot CLI / Agent prompt execution (supports stdin piping & --json)")
    p_run.add_argument("model", help="Catalog alias, local checkpoint path, or HF repo ID")
    p_run.add_argument("prompt", nargs="?", default="", help="Prompt text (optional if piped via stdin)")
    p_run.add_argument("--system", default="", help="Optional system instruction prepended to the prompt")
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--max-model-len", type=int, default=4096)
    p_run.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p_run.add_argument("--auto-pull", action="store_true", help="Auto-download checkpoint if alias is not cached locally")
    p_run.add_argument("--source", default="auto", choices=["auto", "ms", "hf"], help="Download mirror for --auto-pull")
    p_run.add_argument("--json", action="store_true", help="Output structured JSON (ideal for AI agents & pipelines)")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved run config as JSON without loading GPU")
    p_run.set_defaults(func=cmd_run)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible vLLM API server (supports aliases, Dify/LangChain/Agents)")
    p_serve.add_argument("model", help="Catalog alias, local checkpoint path, or HF repo ID")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--served-model-name", default="", help="Override OpenAI `model` name exposed by /v1/models")
    p_serve.add_argument("--max-model-len", type=int, default=4096, help="Maximum context length (default: 4096)")
    p_serve.add_argument("--api-key", default="", help="Optional Bearer API key for /v1/* endpoints")
    p_serve.add_argument("--auto-pull", action="store_true", help="Auto-download checkpoint if alias is not yet cached locally")
    p_serve.add_argument("--source", default="auto", choices=["auto", "ms", "hf"], help="Download mirror for --auto-pull")
    p_serve.add_argument("--print-cmd", action="store_true", help="Print resolved vLLM launch command as JSON and exit")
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

    args, unknown = parser.parse_known_args()
    if args.command == "serve":
        args.vllm_args = unknown
    elif unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
