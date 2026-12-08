import argparse
import json
import statistics
import time
import torch
from vllm import LLM, SamplingParams


def build_distinct_prompts(tokenizer, n_batch: int, target_len: int) -> list[dict]:
    """Build B distinct token-ID prompts of exact length `target_len` (zero prefix-cache sharing)."""
    base_text = (
        "In distributed systems and neural network inference engines, memory bandwidth "
        "utilization determines steady-state decode throughput for large language models. "
        "Quantization schemes pack weights into low-bit representations and fuse dequantization "
        "with matrix multiplication inside Tensor Core tiles. "
    )
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    prompts = []
    for b in range(n_batch):
        # Distinct prefix seed + distinct stride per request so KV blocks are 100% unshared
        seed_ids = tokenizer.encode(f"Request #{b + 101} unique technical context stream: ", add_special_tokens=False)
        seq = list(seed_ids)
        offset = (b * 13) % len(base_ids)
        rotated = base_ids[offset:] + base_ids[:offset]
        while len(seq) < target_len:
            seq.extend(rotated)
        prompts.append({"prompt_token_ids": seq[:target_len]})
    return prompts


def run_benchmark(
    model_path: str,
    context_len: int,
    batches: list[int],
    decode_steps: int,
    repeats: int,
    kv_cache_dtype: str,
    quantization: str | None,
    enforce_eager: bool,
    gpu_memory_utilization: float,
):
    print(f"\n=== Initializing vLLM: model={model_path} ctx={context_len} kv={kv_cache_dtype} quant={quantization} ===", flush=True)
    kwargs = dict(
        model=model_path,
        language_model_only=True,
        dtype="half",
        max_model_len=context_len + decode_steps + 128,
        max_num_seqs=max(batches),
        enable_prefix_caching=False,
        kv_cache_dtype=kv_cache_dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=512,
        enforce_eager=enforce_eager,
        trust_remote_code=True,
    )
    if quantization:
        kwargs["quantization"] = quantization

    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t0
    tok = llm.get_tokenizer()
    print(f"Loaded in {load_s:.2f}s | GPU mem allocated={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    sp_1 = SamplingParams(max_tokens=1, min_tokens=1, ignore_eos=True, temperature=0.0)
    sp_n = SamplingParams(max_tokens=1 + decode_steps, min_tokens=1 + decode_steps, ignore_eos=True, temperature=0.0)

    # Warmup (CUDA Graphs + Triton kernels)
    warm_prompts = build_distinct_prompts(tok, max(batches), min(256, context_len))
    llm.generate(warm_prompts, sp_n, use_tqdm=False)
    torch.cuda.synchronize()

    results = []
    for b in batches:
        prompts = build_distinct_prompts(tok, b, context_len)
        # Warmup at exact batch & context
        llm.generate(prompts, sp_1, use_tqdm=False)
        torch.cuda.synchronize()

        t1_list = []
        tn_list = []
        dec_tps_list = []
        for r in range(repeats):
            torch.cuda.synchronize()
            s0 = time.perf_counter()
            out1 = llm.generate(prompts, sp_1, use_tqdm=False)
            torch.cuda.synchronize()
            dt1 = time.perf_counter() - s0

            torch.cuda.synchronize()
            s1 = time.perf_counter()
            outn = llm.generate(prompts, sp_n, use_tqdm=False)
            torch.cuda.synchronize()
            dtn = time.perf_counter() - s1

            gen_lens = [len(o.outputs[0].token_ids) for o in outn]
            assert all(g == 1 + decode_steps for g in gen_lens), f"Unexpected gen_lens: {gen_lens}"
            dec_dt = max(1e-6, dtn - dt1)
            dec_tps = (b * decode_steps) / dec_dt
            t1_list.append(dt1)
            tn_list.append(dtn)
            dec_tps_list.append(dec_tps)
            print(
                f"  [ctx={context_len} B={b} r={r+1}] t_prefill+1={dt1*1000:.1f}ms | t_prefill+{1+decode_steps}={dtn*1000:.1f}ms | "
                f"pure_decode={dec_dt*1000:.1f}ms -> {dec_tps:.2f} tok/s (per-req {dec_tps/b:.2f})",
                flush=True,
            )

        med_tps = statistics.median(dec_tps_list)
        med_t1 = statistics.median(t1_list)
        med_tn = statistics.median(tn_list)
        med_step_ms = (med_tn - med_t1) * 1000.0 / decode_steps
        row = dict(
            context_len=context_len,
            batch=b,
            decode_steps=decode_steps,
            kv_cache_dtype=kv_cache_dtype,
            decode_tok_s_median=round(med_tps, 2),
            per_req_tok_s=round(med_tps / b, 2),
            step_ms_median=round(med_step_ms, 3),
            prefill_plus_1_ms=round(med_t1 * 1000.0, 1),
            all_decode_tok_s=[round(x, 2) for x in dec_tps_list],
        )
        results.append(row)
        print(f"==> SUMMARY ctx={context_len} B={b}: {row['decode_tok_s_median']} tok/s ({row['step_ms_median']} ms/step)", flush=True)

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--kv", default="auto")
    p.add_argument("--quant", default=None)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    res = run_benchmark(
        args.model, args.ctx, args.batches, args.steps, args.repeats,
        args.kv, args.quant, args.eager, args.gpu_util,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("SAVED:", args.out, flush=True)


if __name__ == "__main__":
    main()
