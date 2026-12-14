"""Live End-to-End Qwen4-35B-A3B-WarpBit-1Bit (v0.6 100% Native 1-Bit MoE + H4-Chirp + Zero-Copy PLE)
with 100%-Active-Warp SMEM 3D MoE v5 Kernel + Exact Native Qwen4 MTP Speculative Decoding on RTX 3060 12 GB!

Measures:
  1. GPU VRAM footprint (resident & peak) for full 56.8B-total (35B-A3B) Qwen4 + 1-layer native MTP drafter.
  2. Live B=1 Autoregressive decode tok/s + real generated Chinese/English/Code text.
  3. Live Native Qwen4 MTP Speculative Decoding (K=1, 2, 3, 4) tok/s, acceptance rate, mean accepted tokens/step,
     and 100% token-for-token lossless parity verification against B=1 greedy output!
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
sys.path.insert(0, "/mnt/d/antigravity/WarpBit")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen4ExpTextConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
)

from warpbit.kernels import get_h4_lib
from warpbit.v6 import VaultKey
from warpbit.v6._ext import get_f2v3_ext

CKPT_DIR = Path(os.environ.get("QWEN4_CKPT_DIR", "/home/ma/v6_verify/Qwen4-35B-A3B-WarpBit-1Bit"))
PLE_DIR = Path(os.environ.get("QWEN4_PLE_DIR", str(CKPT_DIR / "ple_cpu_shards") if (CKPT_DIR / "ple_cpu_shards").is_dir() else "/home/ma/models_warpbit/Qwen4-35B-A3B-WarpBit-1Bit/ple_cpu_shards"))
OUT_JSON = Path(os.environ.get("QWEN4_OUT_JSON", "/mnt/d/antigravity/WarpBit/output/bench_qwen4_35b_1bit_spec.json"))


class _H4Scratch:
    def __init__(self, device: torch.device):
        self.tmp = torch.empty((8, 8 * 262144), device=device, dtype=torch.float32)
        self.prefill = torch.empty((32 * 1024 * 1024,), device=device, dtype=torch.float16)


class WarpBitH4ChirpLinear(nn.Module):
    """4.125-bit F2-Chirp H4 Tensor Core Linear (uses launch_h4_f2chirp128_fp16 + launch_h4_project_fp16)."""

    def __init__(self, qt: torch.Tensor, s: torch.Tensor, rows: int, k: int, scratch: _H4Scratch):
        super().__init__()
        self.register_buffer("h4_qt", qt, persistent=False)
        self.register_buffer("h4_s", s, persistent=False)
        self.rows = rows
        self.k = k
        self.scratch = scratch
        self.lib = get_h4_lib()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.k)
        if x2d.dtype != torch.float16:
            x2d = x2d.to(torch.float16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        m = int(x2d.size(0))
        st = torch.cuda.current_stream(x.device).cuda_stream
        x_h = torch.empty_like(x2d)
        self.lib.launch_h4_f2chirp128_fp16(x2d.data_ptr(), x_h.data_ptr(), m, self.k, st)
        if m <= 32:
            y = torch.empty((m, self.rows), device=x.device, dtype=torch.float16)
            for m0 in range(0, m, 8):
                m1 = min(m, m0 + 8)
                split = 1 if self.rows >= 8192 else (2 if self.k >= 4096 else 1)
                warps = 8 if self.rows >= 4096 else 4
                rt = 2 if self.rows >= 2048 else 1
                self.lib.launch_h4_project_fp16(
                    self.h4_qt.data_ptr(), self.h4_s.data_ptr(),
                    x_h[m0:m1].data_ptr(), y[m0:m1].data_ptr(), self.scratch.tmp.data_ptr(),
                    self.rows, self.k, m1 - m0, split, warps, rt, st,
                )
        else:
            need = self.rows * self.k
            w_f16 = self.scratch.prefill[:need].view(self.rows, self.k)
            self.lib.launch_h4_decode_from_tiled_fp16(
                self.h4_qt.data_ptr(), self.h4_s.data_ptr(), w_f16.data_ptr(), self.rows, self.k, st
            )
            y = F.linear(x_h, w_f16)
        out = y.view(*orig_shape[:-1], self.rows)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


class WarpBitH4Embed(nn.Module):
    """4.125-bit G128 embed_tokens on GPU via launch_h4_embed_fp16."""

    def __init__(self, qr: torch.Tensor, s: torch.Tensor, vocab: int, k: int, out_dtype: torch.dtype):
        super().__init__()
        self.register_buffer("h4_qr", qr, persistent=False)
        self.register_buffer("h4_s", s, persistent=False)
        self.vocab = vocab
        self.k = k
        self.out_dtype = out_dtype
        self.lib = get_h4_lib()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.reshape(-1).to(torch.int64).contiguous()
        n = int(ids.numel())
        out = torch.empty((n, self.k), device=input_ids.device, dtype=torch.float16)
        if n > 0:
            st = torch.cuda.current_stream(input_ids.device).cuda_stream
            self.lib.launch_h4_embed_fp16(
                self.h4_qr.data_ptr(), self.h4_s.data_ptr(), ids.data_ptr(), out.data_ptr(),
                n, self.k, self.vocab, st,
            )
        return out.view(*input_ids.shape, self.k).to(self.out_dtype)


class WarpBitV6MoEExperts(nn.Module):
    """1.00-bit 100%-Active-Warp SMEM 1-Launch 3D MoE Experts (handles T=1 & multi-token spec verify!)."""

    def __init__(
        self,
        gu_p: torch.Tensor, gu_s0: torch.Tensor, gu_sc: torch.Tensor,
        dn_p: torch.Tensor, dn_s0: torch.Tensor, dn_sc: torch.Tensor,
        edge2: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer("gu_p", gu_p, persistent=False)
        self.register_buffer("gu_s0", gu_s0, persistent=False)
        self.register_buffer("gu_sc", gu_sc, persistent=False)
        self.register_buffer("dn_p", dn_p, persistent=False)
        self.register_buffer("dn_s0", dn_s0, persistent=False)
        self.register_buffer("dn_sc", dn_sc, persistent=False)
        self.edge = edge2
        self.bits = int(gu_p.shape[-1]) // 2
        self.ext = get_f2v3_ext()
        self.lh = get_h4_lib()

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # hidden_states: [T, 2048], top_k_index: [T, 8], top_k_weights: [T, 8]
        orig_dtype = hidden_states.dtype
        T, H = hidden_states.shape
        K_top = top_k_index.shape[1]
        x16 = hidden_states.to(torch.float16).contiguous()
        st = torch.cuda.current_stream(hidden_states.device).cuda_stream
        x_rot = torch.empty_like(x16)
        self.lh.launch_h4_f2chirp128_fp16(x16.data_ptr(), x_rot.data_ptr(), T, H, st)

        ids_flat = top_k_index.reshape(-1).to(torch.int64).contiguous()  # [T * 8]
        # 1-Launch 100%-Active SMEM gate_up_proj for ALL T * 8 expert slots!
        gu_out = self.ext.f2_moe_gemv_v4_fp16(self.gu_p, self.gu_s0, self.gu_sc, x_rot, ids_flat, self.edge, self.bits)  # [T*8, 1024]
        gate, up = gu_out.chunk(2, dim=-1)
        mid = (F.silu(gate) * up).contiguous()  # [T*8, 512]
        mid_rot = torch.empty_like(mid)
        self.lh.launch_h4_f2chirp128_fp16(mid.data_ptr(), mid_rot.data_ptr(), T * K_top, mid.size(-1), st)
        # 1-Launch 100%-Active SMEM down_proj for ALL T * 8 expert slots!
        dn_out = self.ext.f2_moe_gemv_v4_fp16(self.dn_p, self.dn_s0, self.dn_sc, mid_rot, ids_flat, self.edge, self.bits)  # [T*8, 2048]
        dn_out = dn_out.view(T, K_top, H)
        out = (dn_out * top_k_weights.to(torch.float16).unsqueeze(-1)).sum(dim=1)
        return out.to(orig_dtype)


class WarpBitMmap4BitPLE(nn.Module):
    """Zero-VRAM mmap 4-bit CPU PLE n-gram embedding reading q4_ple_shard_01..04.safetensors (0.00 GiB GPU!)."""

    def __init__(self, ple_dir: Path, out_dtype: torch.dtype):
        super().__init__()
        self.out_dtype = out_dtype
        self.files = []
        self.shard_loc: list[tuple[int, str, str]] = [None] * 128  # type: ignore
        self.rows_per_shard = 0
        shard_files = sorted(ple_dir.glob("q4_ple_shard_*.safetensors")) or sorted(ple_dir.glob("ple_q4_shard_*.safetensors"))
        for fi, sf in enumerate(shard_files):
            fobj = safe_open(str(sf), framework="pt", device="cpu")
            self.files.append(fobj)
            for k in fobj.keys():
                if k.endswith(".h4_p") or k.endswith(".h4_qr"):
                    # ...shard_<idx>.weight.h4_p or ...shard_<idx>.h4_qr
                    idx = int(k.split("shard_")[1].split(".")[0])
                    if self.rows_per_shard == 0:
                        self.rows_per_shard = int(fobj.get_slice(k).get_shape()[0])
                    suf = ".h4_p" if k.endswith(".h4_p") else ".h4_qr"
                    self.shard_loc[idx] = (fi, k, k[:-len(suf)] + ".h4_s")
        assert all(x is not None for x in self.shard_loc), "Missing PLE shards!"
        self.shifts = torch.arange(0, 32, 4, dtype=torch.int32).view(1, 8)
        self.weight = nn.Parameter(torch.empty(0, device="cpu"), requires_grad=False)  # dummy for execution_device check

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        # ngram_ids: [B, T, 16] on CPU
        shape = ngram_ids.shape
        flat = ngram_ids.reshape(-1).tolist()
        rps = self.rows_per_shard
        out = torch.empty((len(flat), 128), dtype=torch.float32)
        for i, gid in enumerate(flat):
            sid = gid // rps
            row = gid % rps
            if sid >= 128:
                sid = 127
                row = rps - 1
            fi, kp, ks = self.shard_loc[sid]
            fobj = self.files[fi]
            pk = fobj.get_slice(kp)[row, 0, :]       # [16] int32
            sc = float(fobj.get_slice(ks)[row, 0].item())
            nib = (((pk.unsqueeze(1) >> self.shifts) & 15) - 8).reshape(128).float()
            out[i] = nib * sc
        return out.view(*shape, 128).to(self.out_dtype)


class Qwen4NativeMTP(nn.Module):
    """Exact 1-layer native Qwen4 MTP speculative draft head (loaded from warpbit_v6_shard_002.safetensors)."""

    def __init__(self, cfg: Qwen4ExpTextConfig, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.cfg = cfg
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(cfg.hc_count * cfg.hidden_size, group_size=cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        # Single full-attention (indexed_attention) decoder layer, NO PLE
        mtp_cfg = Qwen4ExpTextConfig(**cfg.to_dict())
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["indexed_attention"]
        mtp_cfg.ple_layer_ids = []
        mtp_cfg._attn_implementation = "sdpa"
        self.mtp_cfg = mtp_cfg
        self.layer = Qwen4ExpTextDecoderLayer(mtp_cfg, layer_idx=0)
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(cfg, use_combine=False)

    def forward_step(
        self,
        new_token_id: torch.Tensor,        # [1, T]
        multi_hidden: torch.Tensor,        # [1, T, 4*2048]
        embed_fn,
        rotary_emb,
        lm_head,
        pos_ids: torch.Tensor,             # [3, 1, T]
        mtp_cache: DynamicCache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = embed_fn(new_token_id)                                  # [1, T, 2048]
        e_proj = self.fc_embedding(self.pre_fc_norm_embedding(emb))   # [1, T, 2048]
        h_norm = self.pre_fc_norm_hidden(multi_hidden)                # [1, T, 8192]
        h_proj = self.fc_hidden(h_norm.unflatten(-1, (self.hc_count, self.hidden_size))).flatten(-2)
        # Official Qwen4Exp MTP scheme A: add fc_embedding to every HC stream with unit weight
        combined = h_proj + e_proj.repeat(1, 1, self.hc_count)

        idx_layer = mtp_cache.layers[0]
        full_pos = pos_ids if idx_layer.indexer_position_ids is None else torch.cat([idx_layer.indexer_position_ids, pos_ids], dim=-1)
        idx_layer.indexer_position_ids = full_pos
        pos_emb = rotary_emb(combined, full_pos)

        # Always pass non-None causal mask (QSA indexer inspects attention_mask.dtype!)
        T = new_token_id.shape[1]
        past_len = mtp_cache.get_seq_length()
        tot = past_len + T
        attn_mask = torch.zeros((1, 1, T, tot), device=combined.device, dtype=combined.dtype)
        if T > 1:
            tri = torch.triu(torch.full((T, T), torch.finfo(combined.dtype).min, device=combined.device, dtype=combined.dtype), diagonal=1)
            attn_mask[:, :, :, past_len:] = tri

        out_multi = self.layer(
            combined,
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
            conv_mask=None,
            past_key_values=mtp_cache,
            ple_input_ids=None,
        )
        single = self.hyper_connection_mixer(out_multi)
        logits = lm_head(single[:, -1:, :])
        return logits, out_multi


def _set_submodule(root: nn.Module, path: str, mod: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def _load_qwen4_v6(device: torch.device, dtype: torch.dtype):
    t0 = time.perf_counter()
    raw_cfg = json.loads((CKPT_DIR / "config.json").read_text())["text_config"]
    raw_cfg["model_type"] = "qwen4_exp_text"
    cfg = Qwen4ExpTextConfig(**raw_cfg)
    cfg._attn_implementation = "sdpa"

    # Upload 384B Vault key & build 16KB 1.00-bit edge cache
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
    meta = json.loads((CKPT_DIR / "warpbit_v6_moe_meta.json").read_text())
    gwm = meta["gpu_weight_map"]
    shards = {
        sh_name: safe_open(str(CKPT_DIR / sh_name), framework="pt", device="cpu")
        for sh_name in set(gwm.values())
    }
    def get_t(key: str) -> torch.Tensor:
        return shards[gwm[key]].get_tensor(key)

    sample_gu_key = "model.language_model.layers.0.mlp.experts.gate_up_proj.f2_p"
    expert_bits = int(shards[gwm[sample_gu_key]].get_slice(sample_gu_key).get_shape()[-1]) // 2
    edge2 = ext.build_f2_edge_cache(expert_bits).to(device)
    scratch = _H4Scratch(device)

    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(cfg)
        mtp = Qwen4NativeMTP(cfg, device, dtype)

    # 1. Replace embed_tokens & lm_head
    qr = get_t("model.language_model.embed_tokens.h4_qr").to(device)
    es = get_t("model.language_model.embed_tokens.h4_s").to(device)
    model.model.embed_tokens = WarpBitH4Embed(qr, es, int(qr.size(0)), int(qr.size(1) * 2), dtype)

    lm_qt = get_t("lm_head.h4_qt").to(device)
    lm_s = get_t("lm_head.h4_s").to(device)
    model.lm_head = WarpBitH4ChirpLinear(lm_qt, lm_s, int(lm_s.size(0)), int(lm_s.size(1) * 128), scratch)

    # 2. Replace 40-layer H4-Chirp linears & 1.00-bit 256E MoE experts
    for li in range(cfg.num_hidden_layers):
        pref = f"model.language_model.layers.{li}"
        layer = model.model.layers[li]
        # Replace all H4-Chirp sub-linears
        for sub in [
            "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
            "ple.ple_proj", "ple.key_proj", "ple.value_proj",
        ]:
            k_qt = f"{pref}.{sub}.h4_qt"
            if k_qt in gwm:
                qt = get_t(k_qt).to(device)
                sc = get_t(f"{pref}.{sub}.h4_s").to(device)
                _set_submodule(layer, sub, WarpBitH4ChirpLinear(qt, sc, int(sc.size(0)), int(sc.size(1) * 128), scratch))
        # Replace 256E 1.00-bit MoE experts
        gu_p = get_t(f"{pref}.mlp.experts.gate_up_proj.f2_p").to(device)
        gu_s0 = get_t(f"{pref}.mlp.experts.gate_up_proj.f2_s0").to(device)
        gu_sc = get_t(f"{pref}.mlp.experts.gate_up_proj.f2_sc").to(device)
        dn_p = get_t(f"{pref}.mlp.experts.down_proj.f2_p").to(device)
        dn_s0 = get_t(f"{pref}.mlp.experts.down_proj.f2_s0").to(device)
        dn_sc = get_t(f"{pref}.mlp.experts.down_proj.f2_sc").to(device)
        layer.mlp.experts = WarpBitV6MoEExperts(gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc, edge2)

    # 3. Replace PLE ngram_embedding with Zero-VRAM mmap 4-bit CPU PLE!
    model.model.layers[1].ple.ple_embedding.ngram_embedding = WarpBitMmap4BitPLE(PLE_DIR, dtype)

    # 4. Load all raw BF16/FP32 tensors into model & MTP
    model_sd = {}
    mtp_sd = {}
    for k in gwm:
        if not k.startswith("raw::"):
            continue
        rk = k[5:]
        if rk.startswith("model.visual."):
            continue
        if rk.startswith("model.language_model."):
            t = get_t(k)
            if t.dtype != torch.float32:
                t = t.to(dtype)
            model_sd["model." + rk[len("model.language_model."):]] = t.to(device)
        elif rk.startswith("mtp."):
            t = get_t(k)
            if t.dtype != torch.float32:
                t = t.to(dtype)
            mk = rk[len("mtp."):]
            if mk.startswith("layers.0."):
                mk = "layer." + mk[len("layers.0."):]
            mtp_sd[mk] = t.to(device)

    # Also attach MTP's 1.00-bit 256E MoE experts!
    mtp.layer.mlp.experts = WarpBitV6MoEExperts(
        get_t("mtp.layers.0.mlp.experts.gate_up_proj.f2_p").to(device),
        get_t("mtp.layers.0.mlp.experts.gate_up_proj.f2_s0").to(device),
        get_t("mtp.layers.0.mlp.experts.gate_up_proj.f2_sc").to(device),
        get_t("mtp.layers.0.mlp.experts.down_proj.f2_p").to(device),
        get_t("mtp.layers.0.mlp.experts.down_proj.f2_s0").to(device),
        get_t("mtp.layers.0.mlp.experts.down_proj.f2_sc").to(device),
        edge2,
    )

    # Materialize remaining small buffers (rotary inv_freq, ngram hash buffers)
    model.load_state_dict(model_sd, strict=False, assign=True)
    mtp.load_state_dict(mtp_sd, strict=False, assign=True)
    # Re-init non-persistent buffers on GPU
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg).to(device)
    ng = model.model.layers[1].ple.ple_embedding
    from transformers.models.qwen4_exp.modeling_qwen4_exp import _build_layer_multipliers
    ng.layer_multipliers = _build_layer_multipliers(ng.unigram_vocab_size, ng.ngram_size, ng.ple_layer_index, ng.seed).to(device)
    ng.ngram_heads_vocab_sizes = torch.tensor(ng.head_vocab_sizes, dtype=torch.long, device=device)
    ng.ngram_heads_offsets = torch.tensor(ng.head_offsets, dtype=torch.long, device=device)
    # Check no meta params left
    meta_left = [n for n, p in list(model.named_parameters()) + list(mtp.named_parameters()) if p.is_meta]
    assert not meta_left, f"Meta params remaining: {meta_left[:10]}"

    shards.clear()
    gc.collect()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(device) / 1024**3
    print(f"[LOAD] {CKPT_DIR.name} (40L + 256E {expert_bits/2:.2f}b + Native MTP + Zero-VRAM PLE) loaded in {time.perf_counter()-t0:.2f}s | GPU VRAM = {vram_gb:.2f} GiB!", flush=True)
    return model.eval(), mtp.eval(), cfg, vram_gb


def _snapshot_cache(cache: DynamicCache):
    snap = []
    for lyr in cache.layers:
        if hasattr(lyr, "recurrent_states"):
            conv_s = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lyr.conv_states.items()} if isinstance(lyr.conv_states, dict) else [v.clone() if torch.is_tensor(v) else v for v in lyr.conv_states]
            rec_s = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lyr.recurrent_states.items()} if isinstance(lyr.recurrent_states, dict) else [v.clone() if torch.is_tensor(v) else v for v in lyr.recurrent_states]
            snap.append(("lin", conv_s, rec_s))
        else:
            klen = lyr.keys.shape[-2] if lyr.keys is not None else 0
            ilen = lyr.indexer_keys.shape[-2] if getattr(lyr, "indexer_keys", None) is not None else 0
            plen = lyr.indexer_position_ids.shape[-1] if getattr(lyr, "indexer_position_ids", None) is not None else 0
            snap.append(("idx", klen, ilen, plen))
    return snap


def _restore_cache(cache: DynamicCache, snap):
    for lyr, st in zip(cache.layers, snap):
        if st[0] == "lin":
            _, conv_s, rec_s = st
            if isinstance(conv_s, dict):
                lyr.conv_states = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in conv_s.items()}
                lyr.recurrent_states = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in rec_s.items()}
            else:
                for i, c in enumerate(conv_s):
                    if torch.is_tensor(c):
                        lyr.conv_states[i] = c.clone()
                for i, r in enumerate(rec_s):
                    if torch.is_tensor(r):
                        lyr.recurrent_states[i] = r.clone()
        else:
            _, klen, ilen, plen = st
            if lyr.keys is not None:
                lyr.keys = lyr.keys[:, :, :klen, :].contiguous()
                lyr.values = lyr.values[:, :, :klen, :].contiguous()
            if getattr(lyr, "indexer_keys", None) is not None:
                if lyr.indexer_keys.ndim == 3:
                    lyr.indexer_keys = lyr.indexer_keys[:, :ilen, :].contiguous()
                else:
                    lyr.indexer_keys = lyr.indexer_keys[:, :, :ilen, :].contiguous()
            if getattr(lyr, "indexer_position_ids", None) is not None:
                lyr.indexer_position_ids = lyr.indexer_position_ids[:, :, :plen].contiguous()


@torch.inference_mode()
def _forward_backbone_with_multi(model: Qwen4ExpForCausalLM, input_ids: torch.Tensor, cache: DynamicCache):
    """Exact Qwen4ExpForCausalLM forward returning BOTH logits AND pre-mixer multi_hidden [B, T, 8192] for MTP!"""
    tm = model.model
    inputs_embeds = tm.embed_tokens(input_ids)
    ple_input_ids = input_ids
    past_seen = cache.get_seq_length()
    T = input_ids.shape[1]
    pos_1d = torch.arange(T, device=input_ids.device) + past_seen
    pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)

    idx_layer_id = tm.config.layer_types.index("indexed_attention")
    idx_cache = cache.layers[idx_layer_id]
    full_pos = pos_3d if idx_cache.indexer_position_ids is None else torch.cat([idx_cache.indexer_position_ids, pos_3d], dim=-1)
    idx_cache.indexer_position_ids = full_pos

    tot = past_seen + T
    attn_mask = torch.zeros((1, 1, T, tot), device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    if T > 1:
        tri = torch.triu(torch.full((T, T), torch.finfo(inputs_embeds.dtype).min, device=inputs_embeds.device, dtype=inputs_embeds.dtype), diagonal=1)
        attn_mask[:, :, :, past_seen:] = tri

    pos_emb = tm.rotary_emb(inputs_embeds, full_pos)
    hidden = inputs_embeds.repeat(1, 1, tm.config.hc_count)
    for layer in tm.layers:
        hidden = layer(
            hidden,
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
            conv_mask=None,
            past_key_values=cache,
            ple_input_ids=ple_input_ids,
        )
    multi_hidden = hidden
    single = tm.hyper_connection_mixer(multi_hidden)
    logits = model.lm_head(single)
    return logits, multi_hidden


@torch.inference_mode()
def run_b1_greedy(model, cfg, prompt_ids: torch.Tensor, max_new: int) -> tuple[list[int], float, float]:
    cache = DynamicCache(config=cfg)
    t0 = time.perf_counter()
    logits, _ = _forward_backbone_with_multi(model, prompt_ids, cache)
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0

    nxt = logits[:, -1:, :].argmax(dim=-1)
    out_ids = [int(nxt.item())]

    torch.cuda.synchronize()
    t_dec = time.perf_counter()
    for _ in range(max_new - 1):
        logits, _ = _forward_backbone_with_multi(model, nxt, cache)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        out_ids.append(int(nxt.item()))
    torch.cuda.synchronize()
    dec_s = time.perf_counter() - t_dec
    tps = (max_new - 1) / max(dec_s, 1e-6)
    return out_ids, tps, ttft


@torch.inference_mode()
def run_mtp_speculative(model, mtp: Qwen4NativeMTP, cfg, prompt_ids: torch.Tensor, max_new: int, K: int):
    """Exact Lossless Native Qwen4 MTP Speculative Decoding (K draft tokens -> verify K+1 in 1 pass!)."""
    cache = DynamicCache(config=cfg)
    mtp_cache = DynamicCache(config=mtp.mtp_cfg)

    # Prefill backbone
    logits, multi_h = _forward_backbone_with_multi(model, prompt_ids, cache)
    tok = logits[:, -1:, :].argmax(dim=-1)
    out_ids = [int(tok.item())]
    last_multi = multi_h[:, -1:, :]

    # Seed MTP cache on prompt[:-1] shifted by 1 (standard MTP alignment: position i predicts i+2 using tok_{i+1} + h_i)
    P = prompt_ids.shape[1]
    if P > 1:
        pos_p = torch.arange(P - 1, device=prompt_ids.device).view(1, 1, -1).expand(3, 1, -1)
        _ = mtp.forward_step(prompt_ids[:, 1:], multi_h[:, :-1, :], model.model.embed_tokens, model.model.rotary_emb, model.lm_head, pos_p, mtp_cache)

    torch.cuda.synchronize()
    t_dec = time.perf_counter()
    n_steps = 0
    total_drafts = 0
    total_accepted = 0
    cur_pos = P

    while len(out_ids) < max_new:
        n_steps += 1
        # 1. Draft K tokens using 1-layer native MTP (each step ~1.5 ms!)
        mtp_snap = _snapshot_cache(mtp_cache)
        drafts = []
        d_tok = tok
        d_multi = last_multi
        for j in range(K):
            p_pos = torch.full((3, 1, 1), cur_pos - 1 + j, dtype=torch.long, device=prompt_ids.device)
            d_logits, d_multi = mtp.forward_step(d_tok, d_multi, model.model.embed_tokens, model.model.rotary_emb, model.lm_head, p_pos, mtp_cache)
            d_tok = d_logits.argmax(dim=-1)
            drafts.append(int(d_tok.item()))

        # 2. Verify [tok, d_0, ..., d_{K-1}] in ONE parallel 40-layer pass!
        #    Note: for 100% lossless GDN state rollback when partial accept happens, snapshot before verify.
        main_snap = _snapshot_cache(cache)
        verify_ids = torch.tensor([[int(tok.item())] + drafts], device=prompt_ids.device, dtype=torch.long)  # [1, K+1]
        v_logits, v_multi = _forward_backbone_with_multi(model, verify_ids, cache)
        v_preds = v_logits.argmax(dim=-1)[0].tolist()  # [K+1]: predicts next token after each input

        # Count exact consecutive matches
        n_match = 0
        for j in range(K):
            if v_preds[j] == drafts[j]:
                n_match += 1
            else:
                break
        total_drafts += K
        total_accepted += n_match

        # Accepted tokens = drafts[:n_match] + bonus token v_preds[n_match]
        accepted_new = drafts[:n_match] + [v_preds[n_match]]
        out_ids.extend(accepted_new)

        if n_match == K:
            # ALL K drafts accepted! Zero rollback needed on main cache!
            # Only need 1 extra MTP step to align mtp_cache on the final bonus token (actually mtp_cache already saw tok..d_{K-2}, feed d_{K-1}?)
            _restore_cache(mtp_cache, mtp_snap)
            # Advance mtp_cache with exact verified multi_h[0..K-1] & verify_ids[1..K]
            pos_adv = (torch.arange(K, device=prompt_ids.device) + (cur_pos - 1)).view(1, 1, -1).expand(3, 1, -1)
            # Wait: verify_ids[0] is at cur_pos, so v_multi[:, j] corresponds to pos cur_pos + j
            # Feed (verify_ids[:, 1:], v_multi[:, :-1]) into mtp_cache to keep it 100% synced!
            if K > 0:
                _ = mtp.forward_step(verify_ids[:, 1:], v_multi[:, :-1, :], model.model.embed_tokens, model.model.rotary_emb, model.lm_head, pos_adv + 1, mtp_cache)
            last_multi = v_multi[:, -1:, :]
            tok = torch.tensor([[v_preds[K]]], device=prompt_ids.device, dtype=torch.long)
            cur_pos += (K + 1)
        else:
            # Partial accept (n_match < K): restore exact main_snap and commit only the (n_match + 1) accepted tokens!
            # Wait: if n_match == 0, we only commit verify_ids[:, :1] (1 token); if n_match > 0, commit verify_ids[:, :n_match+1].
            _restore_cache(cache, main_snap)
            _restore_cache(mtp_cache, mtp_snap)
            commit_ids = verify_ids[:, : n_match + 1]
            _, c_multi = _forward_backbone_with_multi(model, commit_ids, cache)
            if n_match > 0:
                pos_adv = (torch.arange(n_match, device=prompt_ids.device) + cur_pos).view(1, 1, -1).expand(3, 1, -1)
                _ = mtp.forward_step(commit_ids[:, 1:], c_multi[:, :-1, :], model.model.embed_tokens, model.model.rotary_emb, model.lm_head, pos_adv, mtp_cache)
            last_multi = c_multi[:, -1:, :]
            tok = torch.tensor([[v_preds[n_match]]], device=prompt_ids.device, dtype=torch.long)
            cur_pos += (n_match + 1)

    torch.cuda.synchronize()
    dec_s = time.perf_counter() - t_dec
    out_ids = out_ids[:max_new]
    tps = (len(out_ids) - 1) / max(dec_s, 1e-6)
    acc_rate = 100.0 * total_accepted / max(total_drafts, 1)
    tau = (total_accepted + n_steps) / max(n_steps, 1)
    return out_ids, tps, acc_rate, tau


def main():
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(str(CKPT_DIR), trust_remote_code=True)
    model, mtp, cfg, vram_gb = _load_qwen4_v6(dev, dtype)

    prompts = [
        ("CN_Science", "请用清晰的中文分点介绍牛顿三大运动定律，并各举一个生活实例：\n"),
        ("Code_Python", "```python\ndef quicksort(arr):\n    \"\"\"In-place or functional quicksort in Python.\"\"\"\n"),
    ]

    # Warmup
    w_ids = torch.tensor([tok.encode("Hello world")], device=dev, dtype=torch.long)
    _ = run_b1_greedy(model, cfg, w_ids, max_new=6)
    torch.cuda.reset_peak_memory_stats(dev)

    results = {"gpu": torch.cuda.get_device_name(0), "resident_vram_gib": round(vram_gb, 3), "prompts": {}}
    for name, prompt in prompts:
        p_ids = torch.tensor([tok.encode(prompt)], device=dev, dtype=torch.long)
        b1_ids, b1_tps, ttft = run_b1_greedy(model, cfg, p_ids, max_new=48)
        b1_txt = tok.decode(b1_ids, skip_special_tokens=True)
        print(f"\n[{name} B=1 Baseline] {b1_tps:.2f} tok/s (TTFT={ttft*1000:.0f}ms) | sample: {b1_txt[:140]!r}", flush=True)

        p_res = {"b1_tok_s": round(b1_tps, 2), "ttft_ms": round(ttft * 1000, 1), "sample": b1_txt[:220], "mtp": {}}
        for K in (1, 2, 3):
            sp_ids, sp_tps, acc_rate, tau = run_mtp_speculative(model, mtp, cfg, p_ids, max_new=48, K=K)
            exact_match = (sp_ids == b1_ids)
            mismatch_at = next((i for i, (a, b) in enumerate(zip(sp_ids, b1_ids)) if a != b), -1)
            p_res["mtp"][f"K={K}"] = {
                "tok_s": round(sp_tps, 2),
                "speedup_vs_b1": round(sp_tps / max(b1_tps, 1e-6), 2),
                "accept_rate_pct": round(acc_rate, 1),
                "mean_tok_per_step": round(tau, 2),
                "lossless_parity": exact_match,
                "first_diff_idx": mismatch_at,
            }
            print(
                f"  [{name} Native MTP K={K}] {sp_tps:.2f} tok/s ({sp_tps/b1_tps:.2f}x) | "
                f"accept={acc_rate:.1f}% (tau={tau:.2f} tok/step) | lossless={exact_match} (diff@{mismatch_at})",
                flush=True,
            )
        results["prompts"][name] = p_res

    results["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(dev) / 1024**3, 3)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== QWEN4-35B-1BIT + MTP SPEC-DECODE REPORT ===\n" + json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
