"""Run a 27B parameter LLM at 2.5-bit Trellis inside a single 12 GB GPU via WarpBit + vLLM."""

import os
import sys
from warpbit.vllm_plugin import install_vllm_patch

install_vllm_patch()
from vllm import LLM, SamplingParams  # noqa: E402


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WARPBIT_MODEL", "Jugan1996/Qwen3.8-27B-WarpBit-v6")
    llm = LLM(
        model=model_dir,
        dtype="half",
        max_model_len=2048,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.95,
        language_model_only=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=96)
    prompts = [
        "Prove concisely why the square root of 2 is irrational:\n",
        "Write a clean Python function implementing QuickSort:\n```python\n",
    ]
    for p in prompts:
        o = llm.generate([p], sp, use_tqdm=False)[0]
        print("\n=== PROMPT:", p)
        print("OUTPUT:", o.outputs[0].text.strip())


if __name__ == "__main__":
    main()
