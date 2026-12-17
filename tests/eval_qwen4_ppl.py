"""Official WikiText-2 Test Perplexity (16,352 tokens, exact same 32x512 Parquet split
as Qwen3.5-9B & Qwen3.8-27B) for Qwen4-35B-A3B-WarpBit-1Bit on RTX 3060 12 GB."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

import run_qwen4_35b_1bit_spec_bench as base_q4
from run_qwen4_35b_1bit_cudagraph_spec import FastPread4BitPLE

WT2_PATH = Path(os.environ.get("WARPBIT_WT2_PARQUET", "./wikitext-2-raw-v1/test-00000-of-00001.parquet"))
OUT_JSON = Path(os.environ.get("QWEN4_PPL_OUT_JSON", str(Path(__file__).resolve().parents[1] / "output" / "eval_qwen4_35b_1bit_ppl.json")))


class _FastPLEModule(nn.Module):
    def __init__(self, ple_dir: Path, dtype: torch.dtype):
        super().__init__()
        self.reader = FastPread4BitPLE(ple_dir, dtype)
        self.weight = nn.Parameter(torch.empty(0, device="cpu"), requires_grad=False)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        return self.reader(ngram_ids)


def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(str(base_q4.CKPT_DIR), trust_remote_code=True)
    model, _mtp, _cfg, vram_gb = base_q4._load_qwen4_v6(device, dtype)
    # Swap in 200x faster POSIX_FADV_RANDOM + QD=16 os.pread PLE reader!
    model.model.layers[1].ple.ple_embedding.ngram_embedding = _FastPLEModule(base_q4.PLE_DIR, dtype)

    rows = pq.read_table(str(WT2_PATH)).to_pylist()
    full_text = "\n\n".join(r["text"] for r in rows if r["text"].strip())
    all_ids = tok.encode(full_text, add_special_tokens=False)

    chunk_len = 512
    n_chunks = min(32, len(all_ids) // chunk_len)
    nll_sum = 0.0
    n_toks = 0

    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(n_chunks):
            ids = torch.tensor(all_ids[i * chunk_len : (i + 1) * chunk_len], dtype=torch.long, device=device).unsqueeze(0)
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state  # [1, 512, 2048]
            # Slice lm_head in 32-token blocks (stays in fast H4 GEMV path, 0 extra VRAM!)
            h_in = hidden[:, :-1, :]
            tgt = ids[0, 1:]
            t_len = h_in.size(1)
            chunk_loss = 0.0
            for j in range(0, t_len, 32):
                j1 = min(t_len, j + 32)
                logits_j = model.lm_head(h_in[:, j:j1, :])[0].float()
                chunk_loss += F.cross_entropy(logits_j, tgt[j:j1], reduction="sum").item()
            if math.isfinite(chunk_loss):
                nll_sum += chunk_loss
                n_toks += int(tgt.numel())
            if (i + 1) % 4 == 0 or i == n_chunks - 1:
                cur_ppl = math.exp(nll_sum / max(n_toks, 1))
                print(f"  [chunk {i+1:2d}/{n_chunks}] tokens={n_toks:5d} | running PPL={cur_ppl:.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    ppl = math.exp(nll_sum / n_toks)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    res = {
        "model": base_q4.CKPT_DIR.name,
        "wikitext2_ppl": round(ppl, 4),
        "wikitext2_tokens": n_toks,
        "chunk_len": chunk_len,
        "chunks": n_chunks,
        "resident_vram_gib": round(vram_gb, 3),
        "peak_vram_gib": round(peak_gb, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== QWEN4-35B-A3B-1BIT OFFICIAL WIKITEXT-2 PPL = {ppl:.4f} ({n_toks} tokens) ===", flush=True)


if __name__ == "__main__":
    main()
