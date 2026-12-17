"""Live Single RTX 3060 12 GB End-to-End Verification & Benchmark for Wave-3 30B MoE Flagships:
  1. Qwen3-Coder-30B-A3B-WarpBit-T1.5 (6.66 GiB GPU, 48L x 128E 1.50b F2-FastReg-v3 + H4-Chirp)
  2. GLM-4.7-Flash-WarpBit-T1.5       (7.34 GiB GPU, 47L x 64E+1S 1.50b F2-FastReg-v3 + H4-Chirp + Lossless MLA)

Measures:
  - Resident & Peak GPU VRAM (100% zero-offload on RTX 3060 12 GB)
  - Official WikiText-2 Test PPL (32 x 512 = 16,352 tokens, exact Parquet split)
  - Live B=1 Decode Speed (tok/s, 128-token real generation with KV cache)
  - Live Python exec() Coding pass@1 (10 algorithmic unit tests)
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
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
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from run_qwen4_35b_1bit_spec_bench import WarpBitH4ChirpLinear, WarpBitH4Embed, _H4Scratch
from warpbit.kernels import get_h4_lib
from warpbit.v6 import VaultKey
from warpbit.v6._ext import get_f2v3_ext

WT2_PATH = Path(os.environ.get("WARPBIT_WT2_PARQUET", "./wikitext-2-raw-v1/test-00000-of-00001.parquet"))
OUT_JSON = Path(os.environ.get("WARPBIT_OUT_JSON", str(Path(__file__).resolve().parents[1] / "output" / "eval_wave3_moes.json")))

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


class WarpBitV6MoEExperts(nn.Module):
    """1.50-bit (bits=3) 100%-Active-Warp SMEM 1-Launch 3D MoE Experts (v5 for B=1 decode, v4 for prefill)."""

    def __init__(self, gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge3):
        super().__init__()
        self.register_buffer("gu_p", gu_p, persistent=False)
        self.register_buffer("gu_s0", gu_s0, persistent=False)
        self.register_buffer("gu_sc", gu_sc, persistent=False)
        self.register_buffer("dn_p", dn_p, persistent=False)
        self.register_buffer("dn_s0", dn_s0, persistent=False)
        self.register_buffer("dn_sc", dn_sc, persistent=False)
        self.edge3 = edge3
        self.ext = get_f2v3_ext()
        self.lh = get_h4_lib()
        self.has_v5 = hasattr(self.ext, "f2_moe_gemv_v5_fp16")

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        T, H = hidden_states.shape
        K_top = top_k_index.shape[1]
        x16 = hidden_states.to(torch.float16).contiguous()
        st = torch.cuda.current_stream(hidden_states.device).cuda_stream
        x_rot = torch.empty_like(x16)
        self.lh.launch_h4_f2chirp128_fp16(x16.data_ptr(), x_rot.data_ptr(), T, H, st)

        ids_flat = top_k_index.reshape(-1).to(torch.int64).contiguous()
        if T == 1 and self.has_v5:
            gu_out = self.ext.f2_moe_gemv_v5_fp16(self.gu_p, self.gu_s0, self.gu_sc, x_rot, ids_flat, self.edge3, 3)
        else:
            gu_out = self.ext.f2_moe_gemv_v4_fp16(self.gu_p, self.gu_s0, self.gu_sc, x_rot, ids_flat, self.edge3, 3)
        gate, up = gu_out.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()
        mid_rot = torch.empty_like(mid)
        self.lh.launch_h4_f2chirp128_fp16(mid.data_ptr(), mid_rot.data_ptr(), T * K_top, mid.size(-1), st)
        if T == 1 and self.has_v5:
            dn_out = self.ext.f2_moe_gemv_v5_fp16(self.dn_p, self.dn_s0, self.dn_sc, mid_rot, ids_flat, self.edge3, 3)
        else:
            dn_out = self.ext.f2_moe_gemv_v4_fp16(self.dn_p, self.dn_s0, self.dn_sc, mid_rot, ids_flat, self.edge3, 3)
        dn_out = dn_out.view(T, K_top, H)
        out = (dn_out * top_k_weights.to(torch.float16).unsqueeze(-1)).sum(dim=1)
        return out.to(orig_dtype)


def _extract_code(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    return m[-1].strip() if m else text.strip()


class ChunkedH4LMHead(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.size(1) > 32:
            return torch.cat([self.inner(x[:, j : j + 32, :]) for j in range(0, x.size(1), 32)], dim=1)
        return self.inner(x)


def load_v6_moe_causal_lm(ckpt_dir: Path, device: torch.device, dtype: torch.dtype):
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    cfg._attn_implementation = "sdpa"

    ext = get_f2v3_ext()
    vk_raw = json.loads((ckpt_dir / "vault_key_384b.json").read_text(encoding="utf-8"))
    vault = VaultKey(
        name=vk_raw["name"],
        p_ord=torch.tensor(vk_raw["p_ord"], dtype=torch.uint8),
        p_pos=torch.tensor(vk_raw["p_pos"], dtype=torch.uint8),
        c_phi=torch.tensor(vk_raw["c_phi"], dtype=torch.int64),
        digest=torch.tensor(vk_raw["digest"], dtype=torch.uint8),
    )
    vault.upload_to_gpu(device)
    edge3 = ext.build_f2_edge_cache(3).to(device)
    scratch = _H4Scratch(device)

    meta = json.loads((ckpt_dir / "warpbit_v6_moe_meta.json").read_text(encoding="utf-8"))
    gwm = meta["gpu_weight_map"]
    shards = {sh: safe_open(str(ckpt_dir / sh), framework="pt", device="cpu") for sh in set(gwm.values())}

    def get_t(key: str) -> torch.Tensor:
        return shards[gwm[key]].get_tensor(key)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    # 1. Embed & LM head
    qr = get_t("model.embed_tokens.h4_qr").to(device)
    es = get_t("model.embed_tokens.h4_s").to(device)
    model.model.embed_tokens = WarpBitH4Embed(qr, es, int(qr.size(0)), int(qr.size(1) * 2), dtype)

    lm_qt = get_t("lm_head.h4_qt").to(device)
    lm_s = get_t("lm_head.h4_s").to(device)
    model.lm_head = ChunkedH4LMHead(WarpBitH4ChirpLinear(lm_qt, lm_s, int(lm_s.size(0)), int(lm_s.size(1) * 128), scratch))

    # 2. Replace every H4-Chirp linear across main layers (0..n_layers-1) automatically!
    n_layers = int(cfg.num_hidden_layers)
    h4_prefixes = {k[:-6] for k in gwm if k.endswith(".h4_qt") and k != "lm_head.h4_qt"}
    for pref in sorted(h4_prefixes):
        parts = pref.split(".")
        if len(parts) >= 3 and parts[1] == "layers" and parts[2].isdigit() and int(parts[2]) >= n_layers:
            continue  # Skip native MTP drafter layer (e.g. GLM-4.7 layer 47)
        parent = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        qt = get_t(f"{pref}.h4_qt").to(device)
        sc = get_t(f"{pref}.h4_s").to(device)
        setattr(parent, parts[-1], WarpBitH4ChirpLinear(qt, sc, int(sc.size(0)), int(sc.size(1) * 128), scratch))

    # 3. Replace routed MoE experts across layers with 1.50-bit 1-launch 3D WarpBitV6MoEExperts
    n_exp = int(getattr(cfg, "num_experts", None) or getattr(cfg, "n_routed_experts", 0))
    for li in range(n_layers):
        layer = model.model.layers[li]
        if not hasattr(layer.mlp, "experts"):
            continue
        pref = f"model.layers.{li}"
        gu_p = torch.stack([
            torch.cat([get_t(f"{pref}.mlp.experts.{e}.gate_proj.f2_p"), get_t(f"{pref}.mlp.experts.{e}.up_proj.f2_p")], dim=0)
            for e in range(n_exp)
        ], dim=0).to(device)
        gu_s0 = torch.stack([
            torch.cat([get_t(f"{pref}.mlp.experts.{e}.gate_proj.f2_s0"), get_t(f"{pref}.mlp.experts.{e}.up_proj.f2_s0")], dim=0)
            for e in range(n_exp)
        ], dim=0).to(device)
        gu_sc = torch.stack([
            torch.cat([get_t(f"{pref}.mlp.experts.{e}.gate_proj.f2_sc"), get_t(f"{pref}.mlp.experts.{e}.up_proj.f2_sc")], dim=0)
            for e in range(n_exp)
        ], dim=0).to(device)
        dn_p = torch.stack([get_t(f"{pref}.mlp.experts.{e}.down_proj.f2_p") for e in range(n_exp)], dim=0).to(device)
        dn_s0 = torch.stack([get_t(f"{pref}.mlp.experts.{e}.down_proj.f2_s0") for e in range(n_exp)], dim=0).to(device)
        dn_sc = torch.stack([get_t(f"{pref}.mlp.experts.{e}.down_proj.f2_sc") for e in range(n_exp)], dim=0).to(device)
        layer.mlp.experts = WarpBitV6MoEExperts(gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge3)

    # 4. Load all raw BF16/FP32 weights (norms, routers, e_score_correction_bias, MLA q_a_proj/kv_a_proj)
    raw_sd = {}
    for k in gwm:
        if not k.startswith("raw::"):
            continue
        rk = k[5:]
        t = get_t(k)
        if t.dtype != torch.float32:
            t = t.to(dtype)
        raw_sd[rk] = t.to(device)
    model.load_state_dict(raw_sd, strict=False, assign=True)

    # Re-instantiate rotary_emb on real GPU (was on meta!)
    rot_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rot_cls(config=cfg).to(device)

    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not meta_left, f"Meta params remaining: {meta_left[:10]}"

    shards.clear()
    gc.collect()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(device) / 1024**3
    print(f"[LOAD OK] {ckpt_dir.name} loaded in {time.perf_counter()-t0:.2f}s | Resident VRAM={vram_gb:.3f} GiB", flush=True)
    return model.eval(), vram_gb, meta


@torch.inference_mode()
def eval_one(name: str, ckpt_dir: Path, device: torch.device) -> dict:
    gc.collect()
    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    model, res_gb, meta = load_v6_moe_causal_lm(ckpt_dir, device, torch.bfloat16)

    # 1. Official WikiText-2 Test PPL (32 x 512 = 16,352 tokens)
    rows = pq.read_table(str(WT2_PATH)).to_pylist()
    full_text = "\n\n".join(r["text"] for r in rows if r["text"].strip())
    all_ids = tok.encode(full_text, add_special_tokens=False)
    chunk_len = 512
    n_chunks = min(32, len(all_ids) // chunk_len)
    nll_sum, n_toks = 0.0, 0
    t_ppl = time.perf_counter()
    for i in range(n_chunks):
        ids = torch.tensor(all_ids[i * chunk_len : (i + 1) * chunk_len], dtype=torch.long, device=device).unsqueeze(0)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        h_in = hidden[:, :-1, :]
        targets = ids[0, 1:]
        for j in range(0, h_in.size(1), 32):
            j1 = min(h_in.size(1), j + 32)
            logits_j = model.lm_head(h_in[:, j:j1, :])[0].float()
            nll_sum += float(F.cross_entropy(logits_j, targets[j:j1], reduction="sum").item())
        n_toks += int(targets.numel())
        if (i + 1) % 8 == 0 or i == n_chunks - 1:
            print(f"  [{name} WT2 {i+1:2d}/{n_chunks}] running PPL={math.exp(nll_sum/n_toks):.4f}", flush=True)
    ppl = math.exp(nll_sum / n_toks)
    print(f"  [{name}] Official WT2 Test PPL ({n_toks} tok) = {ppl:.4f} in {time.perf_counter()-t_ppl:.1f}s", flush=True)

    # 2. Live B=1 Decode Speed (128 tokens)
    prompt = "Write a concise Python implementation of an LRU cache with O(1) get and put operations."
    msgs = [{"role": "user", "content": prompt}]
    inp_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(inp_txt, return_tensors="pt").to(device)
    # Warmup 8 tokens
    _ = model.generate(**inp, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_ids = model.generate(**inp, max_new_tokens=128, do_sample=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_n = int(out_ids.shape[1] - inp["input_ids"].shape[1])
    tok_s = gen_n / max(dt, 1e-6)
    sample_out = tok.decode(out_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"  [{name}] Live B=1 Decode: {gen_n} tok in {dt:.2f}s = {tok_s:.2f} tok/s", flush=True)
    print(f"  [{name}] Sample preview: {sample_out[:220].replace(chr(10), ' ')}", flush=True)

    # 3. Live Python exec() Coding pass@1 (10 official tasks)
    passed = 0
    details = []
    for tname, desc, test_code in CODE_TASKS:
        m_chat = [{"role": "user", "content": desc + " Output ONLY the Python function in a ```python``` block."}]
        txt = tok.apply_chat_template(m_chat, tokenize=False, add_generation_prompt=True)
        ti = tok(txt, return_tensors="pt").to(device)
        oi = model.generate(**ti, max_new_tokens=320, do_sample=False)
        ans = tok.decode(oi[0][ti["input_ids"].shape[1]:], skip_special_tokens=True)
        code = _extract_code(ans)
        ok = False
        try:
            ns = {}
            exec(code + "\n" + test_code, ns, ns)
            ok = True
        except Exception:
            ok = False
        passed += int(ok)
        details.append({"task": tname, "pass": ok})
    pass1_pct = round(100.0 * passed / len(CODE_TASKS), 1)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"  [{name}] Live Python exec() pass@1 = {passed}/{len(CODE_TASKS)} ({pass1_pct:.1f}%) | Peak VRAM = {peak_gb:.3f} GiB", flush=True)

    res = {
        "model": name,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_weights_gib": meta.get("gpu_weights_gib"),
        "expert_sqnr_db": meta.get("expert_sqnr_db"),
        "dense_h4_chirp_sqnr_db": meta.get("dense_h4_chirp_sqnr_db"),
        "resident_vram_gib": round(res_gb, 3),
        "peak_vram_gib": round(peak_gb, 3),
        "wt2_ppl": round(ppl, 4),
        "wt2_tokens": n_toks,
        "b1_decode_tok_s": round(tok_s, 2),
        "python_pass1_pct": pass1_pct,
        "python_passed": passed,
        "python_total": len(CODE_TASKS),
        "python_details": details,
        "sample_preview": sample_out[:400],
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    dev = torch.device("cuda:0")
    results = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    for name, path in [
        ("Qwen3-Coder-30B-A3B-WarpBit-T1.5", Path(os.environ.get("QWEN3_CODER_DIR", "./Qwen3-Coder-30B-A3B-WarpBit-T1.5"))),
        ("GLM-4.7-Flash-WarpBit-T1.5", Path(os.environ.get("GLM47_FLASH_DIR", "./GLM-4.7-Flash-WarpBit-T1.5"))),
    ]:
        if name in results:
            print(f"[SKIP CACHED] {name}: WT2={results[name]['wt2_ppl']} | pass@1={results[name]['python_pass1_pct']}%", flush=True)
            continue
        if path.exists():
            results[name] = eval_one(name, path, dev)
            OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== WAVE-3 MoE LOCAL RTX 3060 VERIFICATION COMPLETE ===", flush=True)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("python_details", "sample_preview")} for k, v in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
