"""Out-of-the-box runner for WarpBit v0.9 quantized nvidia/Nemotron-Labs-Cascade-3-30B-A3B.

Runs both:
  - Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-H4   (24 GB GPU, ~17.4 GiB VRAM, BF16 backbone + H4 experts)
  - Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5 (12 GB GPU, ~10.6 GiB VRAM, H4 backbone + 256S-2.5b experts)

Zero `mamba-ssm` / `causal-conv1d` C++ compilation required (auto-patches 4 upstream `modeling_nemotron_h.py` bugs).

Example:
  python run_warpbit_nemotron.py --repo Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5 \\
      --prompt "Solve step by step: If a train travels 180 km in 2.5 hours, what is its average speed in m/s?"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from warpbit.nemotron_h_engine import NemotronFastGraphDecoder, load_warpbit_nemotron_h


@torch.inference_mode()
def generate_reply(
    model,
    tok,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    fast_decoder: NemotronFastGraphDecoder | None = None,
) -> tuple[str, dict]:
    messages = [{"role": "user", "content": prompt}]
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = f"User: {prompt}\nAssistant:"
    ids = tok(text, return_tensors="pt").input_ids.cuda()

    if fast_decoder is not None and temperature <= 0.0:
        gen, stats = fast_decoder.generate(ids, eos_token_id=tok.eos_token_id, max_new_tokens=max_new_tokens)
        return tok.decode(gen, skip_special_tokens=True), stats

    mod = sys.modules[model.__class__.__module__]
    cache_cls = getattr(mod, "HybridMambaAttentionDynamicCache")
    cache = cache_cls(model.config, batch_size=1, dtype=torch.bfloat16, device="cuda")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, cache_params=cache, use_cache=True)
    logits = out.logits[:, -1, :]
    nxt = torch.argmax(logits, dim=-1, keepdim=True) if temperature <= 0 else torch.multinomial(
        torch.softmax(logits.float() / temperature, dim=-1), num_samples=1
    )
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0

    gen = [int(nxt.item())]
    td0 = time.perf_counter()
    for step in range(max_new_tokens - 1):
        out = model(
            input_ids=nxt,
            cache_params=cache,
            use_cache=True,
            cache_position=torch.tensor([ids.size(1) + step], device="cuda"),
        )
        logits = out.logits[:, -1, :]
        nxt = torch.argmax(logits, dim=-1, keepdim=True) if temperature <= 0 else torch.multinomial(
            torch.softmax(logits.float() / temperature, dim=-1), num_samples=1
        )
        tid = int(nxt.item())
        gen.append(tid)
        if tid == tok.eos_token_id:
            break
    torch.cuda.synchronize()
    td = time.perf_counter() - td0

    reply = tok.decode(gen, skip_special_tokens=True)
    stats = {
        "prompt_tokens": int(ids.size(1)),
        "generated_tokens": len(gen),
        "ttft_s": round(ttft, 2),
        "decode_tok_s": round(max(len(gen) - 1, 1) / max(td, 1e-6), 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
    }
    return reply, stats


def main():
    ap = argparse.ArgumentParser(description="WarpBit v0.9 Nemotron-Cascade-3-30B-A3B Runner")
    ap.add_argument("--repo", type=str, default="Jugan1996/Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5")
    ap.add_argument("--model-dir", type=str, default="", help="Local directory (overrides --repo download)")
    ap.add_argument("--passphrase", type=str, default="", help="Optional VaultKey v2 passphrase for encrypted bundles")
    ap.add_argument("--prompt", type=str, default="", help="Single prompt; omit for interactive chat loop")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable fused CUDA-Graph B=1 decoder")
    args = ap.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else Path(snapshot_download(repo_id=args.repo))
    model, tok, meta = load_warpbit_nemotron_h(model_dir, passphrase=args.passphrase or None)
    fast_dec = None if args.no_cuda_graph else NemotronFastGraphDecoder(model, max_seq_len=4096)
    print(
        f"[WarpBit v0.9] Loaded {model_dir.name} in {meta['runtime_load_s']}s | "
        f"Static VRAM = {meta['runtime_vram_gib']:.3f} GiB | CUDA Graph = {fast_dec is not None}"
    )

    if args.prompt:
        reply, stats = generate_reply(model, tok, args.prompt, args.max_new_tokens, args.temperature, fast_decoder=fast_dec)
        print(f"\n{reply}\n\n[Stats] {stats}")
        return

    print("Interactive mode (type 'exit' to quit):")
    while True:
        try:
            q = input("\nUser> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        reply, stats = generate_reply(model, tok, q, args.max_new_tokens, args.temperature, fast_decoder=fast_dec)
        print(f"\nAssistant>\n{reply}\n\n[Stats] {stats}")


if __name__ == "__main__":
    main()
