"""Minimal 10-second verification script for WarpBit H4-G128 (4.125-bit) on vLLM."""

import os
import sys
from warpbit.vllm_plugin import install_vllm_patch

install_vllm_patch()
from vllm import LLM, SamplingParams  # noqa: E402


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("WARPBIT_MODEL", "Jugan1996/Qwen3.5-9B-WarpBit-H4")
    llm = LLM(
        model=model_dir,
        dtype="half",
        max_model_len=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.92,
        language_model_only=True,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    prompts = [
        "The capital of France is",
        "In GPU matrix multiplication, memory bandwidth is often the bottleneck because",
        "Write a clean Python function implementing binary search:\n```python\n",
    ]
    for o in llm.generate(prompts, sp, use_tqdm=False):
        print("\n=== PROMPT:", o.prompt)
        print("OUTPUT:", o.outputs[0].text.strip())


if __name__ == "__main__":
    main()
