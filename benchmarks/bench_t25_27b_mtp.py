import argparse
import json
import os
import statistics
import time
import torch
from vllm import LLM, SamplingParams

MODEL_DIR = os.environ.get("WARPBIT_MODEL", "./models/Qwen3.5-27B-T2p5-LDLQ")

PROMPTS = [
    ("中文技术", "请用清晰严谨的中文详细解释大语言模型推理中的 KV-Cache 原理、显存瓶颈以及为什么量化和投机解码能显著加速单用户生成。"),
    ("Python代码", "Write a complete, production-quality Python implementation of an LRU cache using a doubly linked list and hash map, including type hints, docstrings, and unit tests."),
    ("英文科普", "Explain in detail how modern GPU memory hierarchies (HBM/GDDR, L2 cache, shared memory, and register files) govern matrix-vector multiplication throughput during LLM decoding."),
    ("逻辑数学", "一个水池有进水管和出水管，单开进水管 6 小时注满，单开出水管 9 小时排空。现在先单独开进水管 2 小时，再同时打开两管，请问总共需要多少小时才能注满水池？请分步推导并验算。"),
]


def run_mode(mode: str, num_spec: int, steps: int, out_json: str):
    print(f"\n==================== MODE={mode} num_spec={num_spec} ====================", flush=True)
    kwargs = dict(
        model=MODEL_DIR,
        language_model_only=True,
        dtype="half",
        max_model_len=832,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.90,
        kv_cache_memory_bytes=1024 * 1024 * 1024,
        max_num_batched_tokens=512,
        trust_remote_code=True,
    )
    if mode == "mtp":
        kwargs["speculative_config"] = {
            "method": "qwen3_5_mtp",
            "num_speculative_tokens": num_spec,
        }
    elif mode == "ngram":
        kwargs["speculative_config"] = {
            "method": "ngram",
            "num_speculative_tokens": num_spec,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        }

    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t0
    tok = llm.get_tokenizer()
    print(f"[LOADED] {load_s:.2f}s | mode={mode} k={num_spec}", flush=True)

    # Format with chat template (disable thinking for crisp direct benchmark)
    formatted = []
    for tag, p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append((tag, txt))

    sp_warm = SamplingParams(max_tokens=32, min_tokens=32, ignore_eos=True, temperature=0.0)
    sp_1 = SamplingParams(max_tokens=1, min_tokens=1, ignore_eos=True, temperature=0.0)
    sp_n = SamplingParams(max_tokens=1 + steps, min_tokens=1 + steps, ignore_eos=True, temperature=0.0)

    # Warmup CUDA graphs
    llm.generate([formatted[0][1]], sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    rows = []
    for tag, txt in formatted:
        # Measure prefill + 1
        torch.cuda.synchronize()
        s0 = time.perf_counter()
        _ = llm.generate([txt], sp_1, use_tqdm=False)
        torch.cuda.synchronize()
        dt1 = time.perf_counter() - s0

        # Measure prefill + 1 + steps
        torch.cuda.synchronize()
        s1 = time.perf_counter()
        outn = llm.generate([txt], sp_n, use_tqdm=False)
        torch.cuda.synchronize()
        dtn = time.perf_counter() - s1

        gen_ids = list(outn[0].outputs[0].token_ids)
        gen_text = outn[0].outputs[0].text
        pure_dt = max(1e-6, dtn - dt1)
        tps = steps / pure_dt
        rows.append({
            "tag": tag,
            "pure_decode_tok_s": round(tps, 2),
            "e2e_tok_s": round((1 + steps) / dtn, 2),
            "prefill_1_ms": round(dt1 * 1000, 1),
            "pure_decode_ms": round(pure_dt * 1000, 1),
            "token_ids": gen_ids,
            "preview": gen_text[:180],
        })
        print(f"  [{tag:10s}] pure_decode={tps:6.2f} tok/s | e2e={(1+steps)/dtn:6.2f} tok/s | prefill+1={dt1*1000:5.1f}ms | dec={pure_dt*1000:6.1f}ms", flush=True)

    med_tps = statistics.median([r["pure_decode_tok_s"] for r in rows])
    mean_tps = statistics.mean([r["pure_decode_tok_s"] for r in rows])
    summary = {
        "mode": mode,
        "num_speculative_tokens": num_spec,
        "steps": steps,
        "load_s": round(load_s, 2),
        "median_tok_s": round(med_tps, 2),
        "mean_tok_s": round(mean_tps, 2),
        "rows": rows,
    }
    print(f"==> SUMMARY mode={mode} k={num_spec}: median={med_tps:.2f} tok/s | mean={mean_tps:.2f} tok/s", flush=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_DIR, help="Local path or Hugging Face repo ID")
    p.add_argument("--mode", choices=["baseline", "mtp", "ngram"], required=True)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    MODEL_DIR = args.model
    run_mode(args.mode, args.k, args.steps, args.out)
