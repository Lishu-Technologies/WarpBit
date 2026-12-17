"""Official WikiText-2 Test Perplexity (16,352 tokens, exact same 32x512 Parquet split
as Qwen3.5-9B / Qwen3.8-27B / Qwen4-35B) + Live End-to-End B=1 Decode Speed (tok/s)
for Qwen3-Omni-30B-A3B-WarpBit-T1.5 (v0.6 1.50-bit 128E + H4-Chirp) on RTX 3060 12 GB."""

from __future__ import annotations

import gc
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
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerForConditionalGeneration
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextRotaryEmbedding

from run_qwen4_35b_1bit_spec_bench import WarpBitH4ChirpLinear, WarpBitH4Embed, _H4Scratch
from warpbit.kernels import get_h4_lib
from warpbit.v6 import VaultKey
from warpbit.v6._ext import get_f2v3_ext

CKPT_DIR = Path(os.environ.get("WARPBIT_CKPT_DIR", "./Qwen3-Omni-30B-A3B-WarpBit-T1.5"))
WT2_PATH = Path(os.environ.get("WARPBIT_WT2_PARQUET", "./wikitext-2-raw-v1/test-00000-of-00001.parquet"))
OUT_JSON = Path(os.environ.get("WARPBIT_OUT_JSON", str(Path(__file__).resolve().parents[1] / "output" / "eval_qwen3_omni_30b_t15.json")))


class WarpBitV6OmniExperts(nn.Module):
    """1.50-bit (bits=3) 100%-Active-Warp SMEM 1-Launch 3D MoE Experts for Qwen3-Omni Thinker (128E Top-8)."""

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

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        T, H = hidden_states.shape
        K_top = top_k_index.shape[1]
        x16 = hidden_states.to(torch.float16).contiguous()
        st = torch.cuda.current_stream(hidden_states.device).cuda_stream
        x_rot = torch.empty_like(x16)
        self.lh.launch_h4_f2chirp128_fp16(x16.data_ptr(), x_rot.data_ptr(), T, H, st)

        ids_flat = top_k_index.reshape(-1).to(torch.int64).contiguous()
        gu_out = self.ext.f2_moe_gemv_v4_fp16(self.gu_p, self.gu_s0, self.gu_sc, x_rot, ids_flat, self.edge3, 3)
        gate, up = gu_out.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()
        mid_rot = torch.empty_like(mid)
        self.lh.launch_h4_f2chirp128_fp16(mid.data_ptr(), mid_rot.data_ptr(), T * K_top, mid.size(-1), st)
        dn_out = self.ext.f2_moe_gemv_v4_fp16(self.dn_p, self.dn_s0, self.dn_sc, mid_rot, ids_flat, self.edge3, 3)
        dn_out = dn_out.view(T, K_top, H)
        out = (dn_out * top_k_weights.to(torch.float16).unsqueeze(-1)).sum(dim=1)
        return out.to(orig_dtype)


def load_qwen3_omni_thinker_v6(device: torch.device, dtype: torch.dtype):
    t0 = time.perf_counter()
    cfg = Qwen3OmniMoeConfig.from_json_file(str(CKPT_DIR / "config.json"))
    tcfg = cfg.thinker_config
    tcfg.text_config._attn_implementation = "sdpa"

    ext = get_f2v3_ext()
    vk_raw = json.loads((CKPT_DIR / "vault_key_384b.json").read_text())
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

    meta = json.loads((CKPT_DIR / "warpbit_v6_moe_meta.json").read_text())
    gwm = meta["gpu_weight_map"]
    shards = {sh: safe_open(str(CKPT_DIR / sh), framework="pt", device="cpu") for sh in set(gwm.values())}

    def get_t(key: str) -> torch.Tensor:
        return shards[gwm[key]].get_tensor(key)

    with torch.device("meta"):
        thinker = Qwen3OmniMoeThinkerForConditionalGeneration(tcfg)

    lm = thinker.model.language_model

    # 1. Embed & LM Head (H4-Chirp)
    qr = get_t("thinker.model.embed_tokens.h4_qr").to(device)
    es = get_t("thinker.model.embed_tokens.h4_s").to(device)
    lm.embed_tokens = WarpBitH4Embed(qr, es, int(qr.size(0)), int(qr.size(1) * 2), dtype)

    lm_qt = get_t("thinker.lm_head.h4_qt").to(device)
    lm_s = get_t("thinker.lm_head.h4_s").to(device)
    thinker.lm_head = WarpBitH4ChirpLinear(lm_qt, lm_s, int(lm_s.size(0)), int(lm_s.size(1) * 128), scratch)

    n_layers = tcfg.text_config.num_hidden_layers
    n_exp = tcfg.text_config.num_experts

    # 2. 48 Layers: H4-Chirp QKV/O + 1.50-bit 128E stacked 3D MoE experts
    for li in range(n_layers):
        pref = f"thinker.model.layers.{li}"
        layer = lm.layers[li]
        for sub in ("q_proj", "k_proj", "v_proj", "o_proj"):
            qt = get_t(f"{pref}.self_attn.{sub}.h4_qt").to(device)
            sc = get_t(f"{pref}.self_attn.{sub}.h4_s").to(device)
            setattr(layer.self_attn, sub, WarpBitH4ChirpLinear(qt, sc, int(sc.size(0)), int(sc.size(1) * 128), scratch))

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

        layer.mlp.experts = WarpBitV6OmniExperts(gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge3)

    # 3. Raw BF16/FP32 norms & routers for thinker language_model
    lm_sd = {}
    for k in gwm:
        if not k.startswith("raw::thinker.model."):
            continue
        rk = k[len("raw::thinker.model."):]
        if rk.startswith("layers.") or rk.startswith("norm."):
            t = get_t(k)
            if t.dtype != torch.float32:
                t = t.to(dtype)
            lm_sd[rk] = t.to(device)

    lm.load_state_dict(lm_sd, strict=False, assign=True)
    lm.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(tcfg.text_config).to(device)

    meta_left = [n for n, p in list(lm.named_parameters()) + list(thinker.lm_head.named_parameters()) if p.is_meta]
    assert not meta_left, f"Meta params remaining: {meta_left[:10]}"

    shards.clear()
    gc.collect()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(device) / 1024**3
    print(f"[LOAD] Qwen3-Omni-30B-A3B-T1.5 Thinker (48L x 128E) loaded in {time.perf_counter()-t0:.2f}s | Thinker VRAM={vram_gb:.3f} GiB", flush=True)
    return lm.eval(), thinker.lm_head.eval(), vram_gb


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ppl", type=float, default=None)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(str(CKPT_DIR), trust_remote_code=True)
    lm, lm_head, vram_gb = load_qwen3_omni_thinker_v6(device, dtype)

    # 1. Official WikiText-2 Test PPL (32 x 512 = 16,352 tokens)
    if args.skip_ppl is not None:
        ppl = float(args.skip_ppl)
        n_toks = 16352
        print(f"[1. Official WikiText-2 Test PPL (cached)] PPL = {ppl:.4f} ({n_toks} tokens)", flush=True)
    else:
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
                hidden = lm(input_ids=ids, use_cache=False).last_hidden_state
                h_in = hidden[:, :-1, :]
                tgt = ids[0, 1:]
                chunk_loss = 0.0
                for j in range(0, h_in.size(1), 32):
                    j1 = min(h_in.size(1), j + 32)
                    logits_j = lm_head(h_in[:, j:j1, :])[0].float()
                    chunk_loss += F.cross_entropy(logits_j, tgt[j:j1], reduction="sum").item()
                if math.isfinite(chunk_loss):
                    nll_sum += chunk_loss
                    n_toks += int(tgt.numel())
                if (i + 1) % 8 == 0 or i == n_chunks - 1:
                    print(f"  [WT2 chunk {i+1:2d}/{n_chunks}] tokens={n_toks:5d} | running PPL={math.exp(nll_sum/max(n_toks,1)):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        ppl = math.exp(nll_sum / n_toks)
        print(f"\n[1. Official WikiText-2 Test PPL] PPL = {ppl:.4f} ({n_toks} tokens)", flush=True)

    # 2. Live End-to-End B=1 Decode Speed (128 tokens with KV Cache)
    from transformers.cache_utils import DynamicCache
    prompt = (
        "<|im_start|>system\nYou are Qwen, a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nExplain Newton's three laws of motion clearly with one real-world example each.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    in_ids = tok.encode(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        # Warmup 4 tokens
        cache = DynamicCache()
        out = lm(input_ids=in_ids, past_key_values=cache, use_cache=True)
        nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        for _ in range(3):
            out = lm(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        torch.cuda.synchronize()

        # Timed 128-token B=1 decode
        cache = DynamicCache()
        out = lm(input_ids=in_ids, past_key_values=cache, use_cache=True)
        nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        gen_ids = [int(nxt.item())]
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        n_gen = 128
        for _ in range(n_gen - 1):
            out = lm(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            gen_ids.append(int(nxt.item()))
            if gen_ids[-1] == tok.eos_token_id:
                break
        torch.cuda.synchronize()
        dt_dec = time.perf_counter() - t_dec0

    decode_toks = len(gen_ids) - 1
    b1_tps = decode_toks / max(dt_dec, 1e-6)
    sample_text = tok.decode(gen_ids, skip_special_tokens=True)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"[2. Live B=1 Decode Speed] {decode_toks} tok in {dt_dec:.2f}s = {b1_tps:.2f} tok/s | Peak VRAM={peak_gb:.3f} GiB", flush=True)
    print(f"    Sample: {sample_text[:240]}...", flush=True)

    res = {
        "model": "Qwen3-Omni-30B-A3B-WarpBit-T1.5",
        "wikitext2_ppl": round(ppl, 4),
        "wikitext2_tokens": n_toks,
        "b1_decode_tok_s": round(b1_tps, 2),
        "decode_tokens": decode_toks,
        "thinker_vram_gib": round(vram_gb, 3),
        "peak_vram_gib": round(peak_gb, 3),
        "sample": sample_text[:300],
    }
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== SAVED {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
