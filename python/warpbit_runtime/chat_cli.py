# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoints for local WarpBit LLM & VLM inference: `warpbit-chat` and `warpbit-serve`."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

from .llm import LoadedWarpBitLLM, load_warpbit_llm


def _format_chat_prompt(llm: LoadedWarpBitLLM, messages: List[Dict[str, Any]], has_images: bool = False) -> str:
    if has_images and llm.processor is not None and hasattr(llm.processor, "apply_chat_template"):
        try:
            return str(
                llm.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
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


def _extract_openai_messages(raw_messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Normalize OpenAI chat messages (string or multimodal content blocks) and collect image inputs."""
    norm_msgs: List[Dict[str, Any]] = []
    images: List[str] = []
    for m in raw_messages:
        role = str(m["role"])
        content = m["content"]
        if isinstance(content, str):
            norm_msgs.append({"role": role, "content": content})
            continue
        blocks: List[Dict[str, Any]] = []
        for item in content:
            itype = str(item.get("type", "text"))
            if itype == "text":
                blocks.append({"type": "text", "text": str(item.get("text", ""))})
            elif itype == "image_url":
                img_obj = item.get("image_url")
                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                if url:
                    images.append(url)
                    blocks.append({"type": "image"})
            elif itype == "image":
                src = item.get("image") or item.get("url") or ""
                if src:
                    images.append(str(src))
                    blocks.append({"type": "image"})
        norm_msgs.append({"role": role, "content": blocks})
    return norm_msgs, images


def main_chat(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="warpbit-chat",
        description="Run local WarpBit compressed LLMs & VLMs directly on consumer NVIDIA/AMD GPUs (12 GB+).",
    )
    parser.add_argument("--model", required=True, help="Path to the WarpBit .gguf checkpoint.")
    parser.add_argument("--mmproj", default="auto", help="Path to companion mmproj-*.gguf ('auto' or 'none').")
    parser.add_argument("--meta-dir", default=None, help="Directory with config.json & tokenizer files (defaults to GGUF directory).")
    parser.add_argument("--library", default=None, help="Optional explicit path to native .dll/.so.")
    parser.add_argument("--prompt", default=None, help="Single-shot prompt (omit for interactive terminal chat).")
    parser.add_argument("--image", action="append", default=None, help="Image file path(s) for multimodal VLM queries.")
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
        mmproj_path=args.mmproj,
    )
    vis_str = f"vision=ON ({llm.mmproj_path})" if llm.has_vision else "vision=OFF"
    print(
        f"[warpbit-chat] Ready in {llm.load_sec:.1f}s | arch={llm.arch} | {vis_str} | "
        f"vocab={llm.vocab_device} head={llm.head_device} | GPU={llm.gpu_allocated_gib:.2f} GiB",
        flush=True,
    )

    try:
        if args.prompt:
            imgs = list(args.image or [])
            if imgs:
                user_content: Any = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": args.prompt}]
            else:
                user_content = args.prompt
            msgs = [
                {"role": "system", "content": args.system},
                {"role": "user", "content": user_content},
            ]
            rendered = _format_chat_prompt(llm, msgs, has_images=bool(imgs))
            _, stats = llm.generate(
                rendered,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream_callback=lambda piece: print(piece, end="", flush=True),
                images=imgs or None,
            )
            print(
                f"\n\n[stats] {stats['generated_tokens']} tok | decode={stats['decode_tok_s']} tok/s | "
                f"prefill={stats['prefill_tok_s']} tok/s | peak_vram={stats['peak_vram_gib']} GiB | "
                f"vision={stats['vision_active']} | fallback={stats['fallback_launches']} | mallocs={stats['hot_path_mallocs']}",
                flush=True,
            )
            return 0

        history: List[Dict[str, Any]] = [{"role": "system", "content": args.system}]
        pending_images: List[str] = list(args.image or [])
        print("Interactive chat ready. Use '/image <path>' to attach an image, or 'exit' to quit.\n", flush=True)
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
            if user_msg.startswith("/image "):
                img_p = user_msg[len("/image ") :].strip().strip('"').strip("'")
                pending_images.append(img_p)
                print(f"  [attached image: {img_p}]", flush=True)
                continue
            turn_imgs = list(pending_images)
            pending_images.clear()
            if turn_imgs:
                history.append(
                    {"role": "user", "content": [{"type": "image"} for _ in turn_imgs] + [{"type": "text", "text": user_msg}]}
                )
            else:
                history.append({"role": "user", "content": user_msg})
            rendered = _format_chat_prompt(llm, history, has_images=bool(turn_imgs))
            print("Assistant> ", end="", flush=True)
            reply, stats = llm.generate(
                rendered,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                stream_callback=lambda piece: print(piece, end="", flush=True),
                images=turn_imgs or None,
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
        description="Serve a local WarpBit GGUF LLM/VLM via an OpenAI-compatible HTTP API.",
    )
    parser.add_argument("--model", required=True, help="Path to the WarpBit .gguf checkpoint.")
    parser.add_argument("--mmproj", default="auto", help="Path to companion mmproj-*.gguf ('auto' or 'none').")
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
        mmproj_path=args.mmproj,
    )
    app = FastAPI(title="WarpBit OpenAI-Compatible Server", version="1.1.1")

    class ChatMsg(BaseModel):
        role: str
        content: Union[str, List[Dict[str, Any]]]

    class ChatReq(BaseModel):
        model: str = args.model_id
        messages: List[ChatMsg]
        max_tokens: int = 256
        temperature: float = 0.0
        top_p: float = 0.9

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": args.model_id,
            "arch": llm.arch,
            "vision": llm.has_vision,
            "gpu_gib": llm.gpu_allocated_gib,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": args.model_id, "object": "model", "owned_by": "warpbit-local"}],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatReq) -> Dict[str, Any]:
        raw_msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        msgs, images = _extract_openai_messages(raw_msgs)
        rendered = _format_chat_prompt(llm, msgs, has_images=bool(images))
        reply, stats = llm.generate(
            rendered,
            max_new_tokens=int(req.max_tokens),
            temperature=float(req.temperature),
            top_p=float(req.top_p),
            images=images or None,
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
