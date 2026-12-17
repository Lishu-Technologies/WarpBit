"""Official-Method End-to-End Evaluation for WarpBit v0.6 LLMs (Qwen3.5-9B H4-Chirp & Qwen3.8-27B v6).

100% Real Official Benchmarks (loaded directly from official Parquet files via pyarrow):
  1. Live B=1 Decode Speed (tok/s) & Chinese Reasoning Quality (official Qwen chat template).
  2. Official WikiText-2 Test Perplexity (exact token NLL via vLLM prompt_logprobs on 20,480 real tokens).
  3. Official ARC-Challenge test split (n=50 real 4-choice science questions).
  4. Official ARC-Easy test split (n=50 real 4-choice science questions).
  5. Official BoolQ validation split (n=50 real reading comprehension yes/no questions).
  6. Official GSM8K main test split (n=25 real grade-school math word problems).
  7. Live Python Code Unit-Test Execution Suite (10 algorithmic problems verified via real `exec()`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq


def _ensure_plugin_child():
    if os.environ.get("_WARPBIT_EVAL_CHILD") != "1":
        env = os.environ.copy()
        repo = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = f"{repo}/warpbit:{repo}"
        env["_WARPBIT_EVAL_CHILD"] = "1"
        raise SystemExit(subprocess.call([sys.executable, __file__, *sys.argv[1:]], env=env))


CODE_TASKS = [
    ("two_sum", "Write a Python function `two_sum(nums, target)` returning a sorted list of two distinct 0-based indices whose values sum to target.", "assert two_sum([2,7,11,15], 9) == [0,1] and two_sum([3,2,4], 6) == [1,2]"),
    ("is_palindrome", "Write a Python function `is_palindrome(s)` ignoring case and non-alphanumeric chars.", "assert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('race a car')"),
    ("fib", "Write a Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1) iteratively.", "assert [fib(i) for i in range(8)] == [0,1,1,2,3,5,8,13] and fib(30) == 832040"),
    ("merge_intervals", "Write a Python function `merge_intervals(iv)` that merges overlapping [start, end] intervals sorted by start.", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]"),
    ("binary_search", "Write a Python function `binary_search(arr, target)` returning index or -1.", "assert binary_search([1,3,5,7,9], 7) == 3 and binary_search([1,3,5], 4) == -1"),
    ("valid_parens", "Write a Python function `valid_parens(s)` checking balanced (), [], {}.", "assert valid_parens('({[]})') and not valid_parens('([)]') and not valid_parens('(')"),
    ("max_subarray", "Write a Python function `max_subarray(nums)` returning the maximum contiguous subarray sum (Kadane).", "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6 and max_subarray([-3,-1,-2]) == -1"),
    ("gcd_list", "Write a Python function `gcd_list(nums)` returning the greatest common divisor of a non-empty list of positive ints.", "assert gcd_list([24, 36, 60]) == 12 and gcd_list([7, 13]) == 1"),
    ("flatten", "Write a Python function `flatten(lst)` recursively flattening nested lists of ints.", "assert flatten([1, [2, [3, 4], 5], 6]) == [1,2,3,4,5,6]"),
    ("top_k_frequent", "Write a Python function `top_k_frequent(nums, k)` returning the k most frequent elements sorted by frequency descending then value ascending.", "assert top_k_frequent([1,1,1,2,2,3], 2) == [1,2] and top_k_frequent([4,4,2,2,1], 2) == [2,4]"),
]


def load_parquet_rows(path: str) -> list[dict]:
    return pq.read_table(path).to_pylist()


def extract_code(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    return text.strip()


def extract_last_number(text: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m_hash = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        return m_hash[-1].replace(",", "").rstrip(".")
    m_box = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m_box:
        return m_box[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def extract_choice(text: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\b([A-E1-5])\b", text[:60])
    if m:
        return m.group(1)
    m2 = re.findall(r"\b([A-E1-5])\b", text)
    return m2[-1] if m2 else None


def main():
    _ensure_plugin_child()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--bench-dir", default=os.environ.get("WARPBIT_BENCH_DIR", "./eval_benchmarks"))
    ap.add_argument("--n-arc", type=int, default=50)
    ap.add_argument("--n-arce", type=int, default=50)
    ap.add_argument("--n-boolq", type=int, default=50)
    ap.add_argument("--n-gsm8k", type=int, default=25)
    ap.add_argument("--wt2-chunks", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem-util", type=float, default=0.0)
    ap.add_argument("--kv-cache-dtype", default="auto")
    args = ap.parse_args()

    from warpbit.vllm_plugin import detect_checkpoint_format, install_vllm_patch
    install_vllm_patch()
    fmt = detect_checkpoint_format(args.model_dir)
    print(f"=== OFFICIAL EVALUATION: {args.model_dir} (format={fmt}) ===", flush=True)

    from vllm import LLM, SamplingParams
    is_lowbit = fmt in ("v6_f2", "v6_256s", "t25", "t25_1024s")
    llm_kwargs = dict(
        model=args.model_dir,
        dtype="half",
        max_model_len=args.max_model_len,
        max_num_seqs=1 if is_lowbit else 4,
        max_num_batched_tokens=512 if is_lowbit else 2048,
        gpu_memory_utilization=(args.gpu_mem_util if args.gpu_mem_util > 0 else (0.95 if is_lowbit else 0.90)),
        language_model_only=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if is_lowbit:
        llm_kwargs["compilation_config"] = {"cudagraph_capture_sizes": [1, 2]}
        llm_kwargs["enable_extensible_kv_cache"] = False
    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()

    def fmt_chat(user_msg: str, enable_thinking: bool = False) -> str:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )

    # 1. Pure B=1 Decode Speed Benchmark (128 tokens, warmup + timed)
    _ = llm.generate([fmt_chat("Say OK.", enable_thinking=False)], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    sp_spd = SamplingParams(temperature=0.0, max_tokens=128)
    p_spd = fmt_chat("请用清晰的中文分点介绍牛顿三大运动定律，并各举一个生活实例。", enable_thinking=False)
    t0 = time.perf_counter()
    o_spd = llm.generate([p_spd], sp_spd, use_tqdm=False)[0]
    dt_spd = time.perf_counter() - t0
    n_tok_spd = len(o_spd.outputs[0].token_ids)
    b1_tps = n_tok_spd / max(dt_spd, 1e-6)
    print(f"\n[1. Live B=1 Chinese Gen & Speed] {n_tok_spd} tok in {dt_spd:.2f}s = {b1_tps:.2f} tok/s", flush=True)
    print(f"    Sample: {o_spd.outputs[0].text.strip()[:280]}...", flush=True)

    bench = Path(args.bench_dir)

    # 2. Official WikiText-2 Test Perplexity (exact prompt_logprobs on 512-tok chunks)
    wt2_ppl = None
    wt2_tokens = 0
    wt2_path = bench / "wikitext-2-raw-v1" / "test-00000-of-00001.parquet"
    if wt2_path.exists():
        rows = load_parquet_rows(str(wt2_path))
        full_text = "\n\n".join(r["text"] for r in rows if r["text"].strip())
        all_ids = tok.encode(full_text, add_special_tokens=False)
        chunk_len = 512
        chunks = [
            {"prompt_token_ids": all_ids[i * chunk_len : (i + 1) * chunk_len]}
            for i in range(min(args.wt2_chunks, len(all_ids) // chunk_len))
        ]
        sp_ppl = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        outs_ppl = llm.generate(chunks, sp_ppl, use_tqdm=False)
        nll_sum = 0.0
        n_toks = 0
        for o in outs_ppl:
            plp = o.prompt_logprobs
            if not plp:
                continue
            for step_lp in plp[1:]:
                if step_lp:
                    # step_lp is dict[token_id -> Logprob]
                    val = next(iter(step_lp.values()))
                    lp = val.logprob if hasattr(val, "logprob") else float(val)
                    if math.isfinite(lp):
                        nll_sum -= lp
                        n_toks += 1
        if n_toks > 0:
            wt2_ppl = math.exp(nll_sum / n_toks)
            wt2_tokens = n_toks
        print(f"[2. Official WikiText-2 Test PPL ({wt2_tokens} toks)] PPL = {wt2_ppl:.4f}", flush=True)

    # 3. Official ARC-Challenge
    arc_rows = load_parquet_rows(str(bench / "ARC-Challenge" / "test-00000-of-00001.parquet"))[: args.n_arc]
    arc_prompts, arc_gold = [], []
    for ex in arc_rows:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        msg = f"Answer the multiple-choice science question with ONLY the single option letter/number.\n\nQuestion: {ex['question']}\n{opts}\n\nAnswer:"
        arc_prompts.append(fmt_chat(msg, enable_thinking=False))
        arc_gold.append(str(ex["answerKey"]).strip())
    arc_outs = llm.generate(arc_prompts, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    arc_ok = sum(1 for o, g in zip(arc_outs, arc_gold) if extract_choice(o.outputs[0].text) == g)
    arc_acc = 100.0 * arc_ok / len(arc_gold)
    print(f"[3. Official ARC-Challenge (n={len(arc_gold)})] {arc_ok}/{len(arc_gold)} = {arc_acc:.2f}%", flush=True)

    # 4. Official ARC-Easy
    arce_rows = load_parquet_rows(str(bench / "ARC-Easy" / "test-00000-of-00001.parquet"))[: args.n_arce]
    arce_prompts, arce_gold = [], []
    for ex in arce_rows:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        msg = f"Answer the multiple-choice science question with ONLY the single option letter/number.\n\nQuestion: {ex['question']}\n{opts}\n\nAnswer:"
        arce_prompts.append(fmt_chat(msg, enable_thinking=False))
        arce_gold.append(str(ex["answerKey"]).strip())
    arce_outs = llm.generate(arce_prompts, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
    arce_ok = sum(1 for o, g in zip(arce_outs, arce_gold) if extract_choice(o.outputs[0].text) == g)
    arce_acc = 100.0 * arce_ok / len(arce_gold)
    print(f"[4. Official ARC-Easy (n={len(arce_gold)})] {arce_ok}/{len(arce_gold)} = {arce_acc:.2f}%", flush=True)

    # 5. Official BoolQ
    bq_rows = load_parquet_rows(str(bench / "data" / "validation-00000-of-00001.parquet"))[: args.n_boolq]
    bq_prompts, bq_gold = [], []
    for ex in bq_rows:
        msg = f"Read the passage and answer the question with ONLY 'Yes' or 'No'.\n\nPassage: {ex['passage'][:900]}\nQuestion: {ex['question']}?\nAnswer:"
        bq_prompts.append(fmt_chat(msg, enable_thinking=False))
        bq_gold.append("yes" if ex["answer"] else "no")
    bq_outs = llm.generate(bq_prompts, SamplingParams(temperature=0.0, max_tokens=10), use_tqdm=False)
    bq_ok = 0
    for o, g in zip(bq_outs, bq_gold):
        txt = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip().lower()
        pred = "yes" if "yes" in txt[:20] else ("no" if "no" in txt[:20] else "")
        if pred == g:
            bq_ok += 1
    bq_acc = 100.0 * bq_ok / len(bq_gold)
    print(f"[5. Official BoolQ (n={len(bq_gold)})] {bq_ok}/{len(bq_gold)} = {bq_acc:.2f}%", flush=True)

    # 6. Official GSM8K Math
    gsm_rows = load_parquet_rows(str(bench / "gsm8k" / "test-00000-of-00001.parquet"))[: args.n_gsm8k]
    gsm_prompts, gsm_gold = [], []
    for ex in gsm_rows:
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        msg = f"Solve this math problem step by step concisely, and end with `#### <number>`.\n\n{ex['question']}"
        gsm_prompts.append(fmt_chat(msg, enable_thinking=False))
        gsm_gold.append(gold)
    gsm_outs = llm.generate(gsm_prompts, SamplingParams(temperature=0.0, max_tokens=384), use_tqdm=False)
    gsm_ok = 0
    for o, g in zip(gsm_outs, gsm_gold):
        pred = extract_last_number(o.outputs[0].text)
        try:
            if pred is not None and abs(float(pred) - float(g)) < 1e-4:
                gsm_ok += 1
        except Exception:
            pass
    gsm_acc = 100.0 * gsm_ok / len(gsm_gold)
    print(f"[6. Official GSM8K Math (n={len(gsm_gold)})] {gsm_ok}/{len(gsm_gold)} = {gsm_acc:.2f}%", flush=True)

    # 7. Live Python Code Unit-Test Execution (HumanEval-style pass@1)
    code_prompts = [
        fmt_chat(f"{desc}\nOutput ONLY a Python code block ```python ... ``` with the function.", enable_thinking=False)
        for _, desc, _ in CODE_TASKS
    ]
    code_outs = llm.generate(code_prompts, SamplingParams(temperature=0.0, max_tokens=256), use_tqdm=False)
    code_ok = 0
    code_details = {}
    for (name, _, test_code), o in zip(CODE_TASKS, code_outs):
        src = extract_code(o.outputs[0].text)
        ns: dict = {}
        try:
            exec(src, ns)
            exec(test_code, ns)
            code_ok += 1
            code_details[name] = "PASS"
        except Exception as e:
            code_details[name] = f"FAIL ({type(e).__name__}: {e})"
    code_acc = 100.0 * code_ok / len(CODE_TASKS)
    print(f"[7. Live Python Code Execution pass@1] {code_ok}/{len(CODE_TASKS)} = {code_acc:.1f}% | {code_details}", flush=True)

    res = {
        "model_dir": args.model_dir,
        "format": fmt,
        "b1_decode_tok_s": round(b1_tps, 2),
        "wikitext2_ppl": round(wt2_ppl, 4) if wt2_ppl is not None else None,
        "wikitext2_tokens": wt2_tokens,
        "arc_challenge_pct": round(arc_acc, 2),
        "arc_challenge_n": len(arc_gold),
        "arc_easy_pct": round(arce_acc, 2),
        "arc_easy_n": len(arce_gold),
        "boolq_pct": round(bq_acc, 2),
        "boolq_n": len(bq_gold),
        "gsm8k_pct": round(gsm_acc, 2),
        "gsm8k_n": len(gsm_gold),
        "code_exec_pass1_pct": round(code_acc, 1),
        "code_details": code_details,
        "chinese_sample": o_spd.outputs[0].text.strip()[:300],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY JSON ===\n" + json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
