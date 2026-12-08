"""Build a clean, deterministic 96x1024 WikiText-2-raw-v1 train calibration tensor."""
import argparse
from pathlib import Path
import torch
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True, help="Path to wikitext-2-raw-v1 train parquet")
    p.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json")
    p.add_argument("--n-seq", type=int, default=96)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--out", type=Path, default=Path("calib_wt2_96x1024.pt"))
    args = p.parse_args()

    tbl = pq.read_table(args.parquet)
    texts = [s for s in tbl["text"].to_pylist() if s and s.strip()]
    full_text = "\n\n".join(texts)
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = tok.encode(full_text, add_special_tokens=False).ids

    stride = (len(ids) - args.seq_len) // args.n_seq
    seqs = [ids[i * stride : i * stride + args.seq_len] for i in range(args.n_seq)]
    calib = torch.tensor(seqs, dtype=torch.long)
    torch.save(calib, args.out)
    print(f"Saved {args.out}: shape={tuple(calib.shape)} ({calib.numel():,} tokens)")


if __name__ == "__main__":
    main()
