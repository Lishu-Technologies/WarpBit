# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoints for local WarpBit LLM inference: `warpbit-chat` and `warpbit-serve`."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

from .llm import LoadedWarpBitLLM, load_warpbit_llm


def _format_chat_prompt(llm: LoadedWarpBitLLM, messages: List[Dict[str, str]]) -> str:
    if hasattr(llm.tokenizer, "apply_chat_template"):
        try:
            return str(
                llm.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    parts.append("assistant:")
    return "\n".join(parts)


def main_chat(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warpbit-chat",
        description="Run local WarpBit compressed LLMs directly on consumer NVIDIA/AMD GPUs (12 GB+).",
    )
    parser.add_argument("--model", required=True, help="Path to the WarpBit .gguf checkpoint.")
    parser.add_argument("--meta-dir", default=None, help="Directory with config.json & tokenizer files (defaults to GGUF directory).")
    parser.add_argument("--library", default=None, help="Optional explicit path to native .dll/.so.")
    parser.add_argument("--prompt", default=None, help="Single-shot prompt (omit for interactive terminal chat).")
    parser.add_argument("--system", default="You are a helpful assistant.", help="System prompt.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum new tokens per reply.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p.")
    parser.add_argument("--vocab-device", choices=("auto", "cpu", "gpu"), default="auto", help="Where to keep token_embd.")
    parser.add_argument("--head-device", choices=("auto", "cpu", "gpu"), default="auto", help="Where to keep lm_head.")
    args = parser.parse_args(argv)

    print(f"[warpbit-chat] Loading {args.model} ...", flush=True)
    llm = load_warpbit_llm(
        args.model,
        meta_dir=args.meta_dir,
        vocab_device=args.vocab_device,
        head_device=args.head_device,
        library_path=args.library,
    )
    print(
        f"[warpbit-chat] Ready in {llm.load_sec:.1f}s | arch={llm.arch} | "
        f"vocab={llm.vocab_device} head={llm.head_device} | GPU={llm.gpu_allocated_gib:.2f} GiB",
        flush=True,
    )

    try:
        if args.prompt:
            msgs = [
                {"role": "system", "content": args.system},
                {"role": "user", "content": args.prompt},
            ]
            rendered = _format_chat_prompt(llm, msgs)
            _, stats = llm.generate(
                rendered,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream_callback=lambda piece: print(piece, end="", flush=True),
            )
            print(
                f"\n\n[stats] {stats['generated_tokens']} tok | decode={stats['decode_tok_s']} tok/s | "
                f"prefill={stats['prefill_tok_s']} tok/s | peak_vram={stats['peak_vram_gib']} GiB | "
                f"fallback={stats['fallback_launches']} | mallocs={stats['hot_path_mallocs']}",
                flush=True,
            )
            return 0

        history: List[Dict[str, str]] = [{"role": "system", "content": args.system}]
        print("Interactive chat ready. Type 'exit' or Ctrl+C to quit.\n", flush=True)
        while True:
            try:
                user_msg = input("User> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_msg:
                continue
            if user_msg.lower() in ("exit", "quit", "/exit", "/quit"):
                break
            history.append({"role": "user", "content": user_msg})
            rendered = _format_chat_prompt(llm, history)
            print("Assistant> ", end="", flush=True)
            reply, stats = llm.generate(
                rendered,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream_callback=lambda piece: print(piece, end="", flush=True),
            )
            history.append({"role": "assistant", "content": reply})
            print(
                f"\n  ({stats['generated_tokens']} tok · {stats['decode_tok_s']} tok/s · peak {stats['peak_vram_gib']} GiB)\n",
                flush=True,
            )
    finally:
        llm.close()
    return 0


def main_serve(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warpbit-serve",
        description="Serve a local WarpBit GGUF model via an OpenAI-compatible HTTP API.",
    )
    parser.add_argument("--model", required=True, help="Path to the WarpBit .gguf checkpoint.")
    parser.add_argument("--meta-dir", default=None, help="Directory with config.json & tokenizer files.")
    parser.add_argument("--library", default=None, help="Optional explicit path to native .dll/.so.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    parser.add_argument("--model-id", default="warpbit-local", help="Exposed OpenAI model ID.")
    parser.add_argument("--vocab-device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--head-device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args(argv)

    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
        import uvicorn
    except ImportError as exc:
        print(
            f"[warpbit-serve] Missing web dependencies ({exc}). Install with: pip install 'warpbit-runtime[llm]'",
            file=sys.stderr,
        )
        return 2

    llm = load_warpbit_llm(
        args.model,
        meta_dir=args.meta_dir,
        vocab_device=args.vocab_device,
        head_device=args.head_device,
        library_path=args.library,
    )
    app = FastAPI(title="WarpBit OpenAI-Compatible Server", version="1.1.0")

    class ChatMsg(BaseModel):
        role: str
        content: str

    class ChatReq(BaseModel):
        model: str = args.model_id
        messages: List[ChatMsg]
        max_tokens: int = 256
        temperature: float = 0.0
        top_p: float = 0.9

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "model": args.model_id, "arch": llm.arch, "gpu_gib": llm.gpu_allocated_gib}

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": args.model_id, "object": "model", "owned_by": "warpbit-local"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatReq) -> Dict[str, Any]:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        rendered = _format_chat_prompt(llm, msgs)
        reply, stats = llm.generate(
            rendered,
            max_new_tokens=int(req.max_tokens),
            temperature=float(req.temperature),
            top_p=float(req.top_p),
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": stats["prompt_tokens"],
                "completion_tokens": stats["generated_tokens"],
                "total_tokens": stats["prompt_tokens"] + stats["generated_tokens"],
            },
        }

    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        llm.close()
    return 0
