"""Resumable Qwen3.5-27B Route B Quantizer for 12 GB RTX 3060:
  - embed_tokens [248320, 5120] : Lossless FP16 (loaded in CPU RAM -> 0.00 GiB GPU VRAM!)
  - 64 Decoder Layers (24.35B)  : 2.5-bit Zero-LUT Irwin-Hall Bitshift Trellis (2.625 b/w, 7.44 GiB GPU!)
                                  + Block-128 FWHT + 256-state Viterbi + Exact Block-LDLQ (GPTQ)
  - lm_head [248320, 5120]      : 4.125-bit H4-G128-GPTQ (0.61 GiB GPU VRAM!)
  - Total GPU Weights           : ~8.08 GiB (leaves ~2.85 GiB for vLLM + KV on RTX 3060 12 GB!)
"""
import ctypes, gc, json, math, time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5TextRotaryEmbedding,
    create_causal_mask,
    create_recurrent_attention_mask,
)

SRC_DIR = Path("./models/Qwen3.5-27B")
CALIB_PARQUET = Path("./csrc/calib/wt2_train.parquet")
OUT_DIR = Path("./output/Qwen3.5-27B-T2p5-LDLQ")
LAYERS_DIR = OUT_DIR / "layers"
LAYERS_DIR.mkdir(parents=True, exist_ok=True)

lib_t = ctypes.CDLL("./csrc/libt2p5_ih.so")
lib_t.launch_viterbi_ih_2p5.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib_t.launch_t2p5_pack_tiled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

lib_h4 = ctypes.CDLL("./csrc/libh4_kernels.so")
lib_h4.launch_h4_pack_tiled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def make_hadamard(n: int, device="cuda") -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

H128 = make_hadamard(128, "cuda")
IH_STD = 9.219544457292887

class ShardReader:
    def __init__(self, src_dir: Path):
        self.wm = json.loads((src_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.src_dir = src_dir
        self._handles = {}

    def get(self, name: str, device="cpu") -> torch.Tensor:
        shard = self.wm[name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(self.src_dir / shard, framework="pt", device="cpu")
        t = self._handles[shard].get_tensor(name)
        return t.to(device) if device != "cpu" else t

    def close(self):
        self._handles.clear()

def build_or_load_calib(n_seq=32, seq_len=1024) -> torch.Tensor:
    cp = OUT_DIR / f"calib_wt2_{n_seq}x{seq_len}.pt"
    if cp.exists():
        return torch.load(cp)
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tbl = pq.read_table(CALIB_PARQUET)
    texts = [s for s in tbl["text"].to_pylist() if s and s.strip()]
    tok = Tokenizer.from_file(str(SRC_DIR / "tokenizer.json"))
    ids = tok.encode("\n\n".join(texts), add_special_tokens=False).ids
    stride = (len(ids) - seq_len) // n_seq
    calib = torch.tensor([ids[i * stride : i * stride + seq_len] for i in range(n_seq)], dtype=torch.long)
    torch.save(calib, cp)
    return calib

def prepare_hinv(H_f64: torch.Tensor, damp_perc: float = 0.02):
    H = H_f64.clone()
    k = H.size(0)
    diag = torch.diag(H)
    dead = diag <= 0
    if dead.any():
        H[dead, dead] = 1.0
    h_diag_f32 = torch.diag(H).float().clamp(min=1e-12)
    damp = damp_perc * torch.mean(torch.diag(H))
    idx = torch.arange(k, device=H.device)
    H[idx, idx] += damp
    for scale in (1.0, 2.0, 5.0, 10.0):
        try:
            H_try = H if scale == 1.0 else (H + (scale - 1.0) * damp * torch.eye(k, device=H.device, dtype=torch.float64))
            L = torch.linalg.cholesky(H_try)
            H_inv = torch.cholesky_inverse(L)
            Hinv_u = torch.linalg.cholesky(H_inv, upper=True).float()
            del H_try, L, H_inv
            return Hinv_u, h_diag_f32, dead
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even at 10x damp")

@torch.inference_mode()
def quantize_t2p5_ldlq(
    W_bf16: torch.Tensor,
    Hinv_u: torch.Tensor,
    h_diag_f32: torch.Tensor,
    dead: torch.Tensor,
    H_orig_f32: torch.Tensor | None = None,
    chunk_rows: int = 8192,
):
    """Exact Block-128 FWHT + 256-State Irwin-Hall Viterbi (2.5-bit) + Block-LDLQ + Coalesced Packing."""
    rows, k = int(W_bf16.size(0)), int(W_bf16.size(1))
    assert rows % 16 == 0 and k % 256 == 0, f"Bad shape {(rows, k)}"
    groups, pgroups = k // 128, k // 256
    stream = torch.cuda.current_stream().cuda_stream

    w_hat_gpu = torch.empty((rows, k), device="cuda", dtype=torch.bfloat16)
    bits_all = torch.empty((rows, k // 2), device="cpu", dtype=torch.uint8)
    s_out = torch.empty((rows, groups), device="cpu", dtype=torch.float16)

    hd_grp = h_diag_f32.view(groups, 128)
    hd_norm = (hd_grp / hd_grp.mean(dim=-1, keepdim=True).clamp(min=1e-12)).contiguous()

    rtn_loss, ldlq_loss, ref_e = 0.0, 0.0, 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rc = r1 - r0
        W_h = torch.matmul(
            W_bf16[r0:r1].to(device="cuda", dtype=torch.float32).view(rc, groups, 128),
            H128,
        ).view(rc, k).contiguous()
        if dead.any():
            W_h[:, dead] = 0.0
        W_orig_h = W_h.clone() if H_orig_f32 is not None else None
        Wh_hat = torch.empty((rc, k), device="cuda", dtype=torch.float32)

        w_hat_raw = torch.empty((rc, 128), device="cuda", dtype=torch.float32)
        bits_tmp = torch.empty((rc, 64), device="cuda", dtype=torch.uint8)

        for g in range(groups):
            c0, c1 = g * 128, (g + 1) * 128
            W_blk = W_h[:, c0:c1]
            dw = hd_norm[g]
            rms = (W_blk.square() * dw.unsqueeze(0)).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
            w_scaled = (W_blk / rms * IH_STD).contiguous()

            lib_t.launch_viterbi_ih_2p5(w_scaled.data_ptr(), dw.data_ptr(), 1, w_hat_raw.data_ptr(), bits_tmp.data_ptr(), rc, stream)

            num = (dw.unsqueeze(0) * W_blk * w_hat_raw).sum(dim=-1)
            den = (dw.unsqueeze(0) * w_hat_raw.square()).sum(dim=-1).clamp(min=1e-12)
            s_f16 = (num / den).to(torch.float16)
            s_out[r0:r1, g] = s_f16.cpu()
            bits_all[r0:r1, g * 64 : (g + 1) * 64] = bits_tmp.cpu()

            W_hat_blk = w_hat_raw * s_f16.float().unsqueeze(-1)
            Wh_hat[:, c0:c1] = W_hat_blk

            if c1 < k:
                E_blk = W_blk - W_hat_blk
                U11 = Hinv_u[c0:c1, c0:c1]
                Err = torch.linalg.solve_triangular(U11.T, E_blk.T, upper=False).T
                W_h[:, c1:] -= torch.matmul(Err, Hinv_u[c0:c1, c1:])

        if H_orig_f32 is not None:
            diff_l = Wh_hat - W_orig_h
            ldlq_loss += float((diff_l * torch.matmul(diff_l, H_orig_f32)).sum().item())
            ref_e += float((W_orig_h * torch.matmul(W_orig_h, H_orig_f32)).sum().item())
            del diff_l, W_orig_h

        w_hat_gpu[r0:r1] = torch.matmul(Wh_hat.view(rc, groups, 128), H128).view(rc, k).to(torch.bfloat16)
        del W_h, Wh_hat, w_hat_raw, bits_tmp

    # Pack full layer's 5-bit symbols into 100%-coalesced (q_u4, q_u1) on GPU!
    b_gpu = bits_all.cuda().contiguous()
    q_u4 = torch.empty((rows // 16, pgroups, 2, 32, 4), device="cuda", dtype=torch.int32)
    q_u1 = torch.empty((rows // 16, pgroups, 2, 32), device="cuda", dtype=torch.int32)
    lib_t.launch_t2p5_pack_tiled(b_gpu.data_ptr(), q_u4.data_ptr(), q_u1.data_ptr(), rows, k, stream)
    torch.cuda.synchronize()
    q_u4_cpu, q_u1_cpu = q_u4.cpu(), q_u1.cpu()
    del b_gpu, q_u4, q_u1, bits_all

    err_pct = math.sqrt(ldlq_loss / ref_e) * 100.0 if (H_orig_f32 is not None and ref_e > 0) else None
    return q_u4_cpu, q_u1_cpu, s_out, w_hat_gpu, err_pct

@torch.inference_mode()
def quantize_lm_head_h4_gptq(W_bf16: torch.Tensor, Hinv_u: torch.Tensor, h_diag_f32: torch.Tensor, dead: torch.Tensor):
    """Exact H4-G128-GPTQ (4.125-bit) for lm_head [248320, 5120] -> 0.61 GiB GPU VRAM!"""
    rows, k = int(W_bf16.size(0)), int(W_bf16.size(1))
    groups = k // 128
    q_out = torch.empty((rows, k), device="cpu", dtype=torch.int8)
    s_out = torch.empty((rows, groups), device="cpu", dtype=torch.float16)
    ratios = [0.64 + 0.02 * i for i in range(19)]
    for r0 in range(0, rows, 16384):
        r1 = min(rows, r0 + 16384)
        rc = r1 - r0
        W_h = torch.matmul(W_bf16[r0:r1].to(device="cuda", dtype=torch.float32).view(rc, groups, 128), H128).view(rc, k).contiguous()
        if dead.any():
            W_h[:, dead] = 0.0
        Q_c = torch.empty((rc, k), device="cuda", dtype=torch.int8)
        S_c = torch.empty((rc, groups), device="cuda", dtype=torch.float16)
        for g in range(groups):
            c0, c1 = g * 128, (g + 1) * 128
            W_blk = W_h[:, c0:c1].clone()
            dw = h_diag_f32[c0:c1].unsqueeze(0)
            amax = W_blk.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
            best_w = torch.full((rc,), float("inf"), device="cuda", dtype=torch.float32)
            best_s = torch.empty((rc,), device="cuda", dtype=torch.float16)
            for alpha in ratios:
                sf16 = (amax * (alpha / 7.5)).to(torch.float16)
                sf32 = sf16.to(torch.float32).clamp(min=1e-7)
                qc = torch.clamp(torch.round(W_blk / sf32), -8.0, 7.0)
                wm = (dw * (W_blk - qc * sf32).square()).sum(dim=1)
                m = wm < best_w
                best_w = torch.where(m, wm, best_w)
                best_s = torch.where(m, sf16.squeeze(1), best_s)
            S_c[:, g] = best_s
            sc = best_s.to(torch.float32).clamp(min=1e-7)
            inv_sc = 1.0 / sc
            Hinv_blk = Hinv_u[c0:c1, c0:c1]
            Err = torch.empty((rc, 128), device="cuda", dtype=torch.float32)
            for j in range(128):
                wc = W_blk[:, j]
                qc = torch.clamp(torch.round(wc * inv_sc), -8.0, 7.0)
                Q_c[:, c0 + j] = qc.to(torch.int8)
                err = (wc - qc * sc) / Hinv_blk[j, j]
                Err[:, j] = err
                if j < 127:
                    W_blk[:, j + 1:] -= err.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0)
            if c1 < k:
                W_h[:, c1:] -= torch.matmul(Err, Hinv_u[c0:c1, c1:])
        q_out[r0:r1] = Q_c.cpu()
        s_out[r0:r1] = S_c.cpu()
        del W_h, Q_c, S_c
    # Pack tiled on GPU
    q_gpu = q_out.cuda().contiguous()
    qt = torch.empty((rows // 16, groups, 2, 32, 4), device="cuda", dtype=torch.int32)
    lib_h4.launch_h4_pack_tiled(q_gpu.data_ptr(), qt.data_ptr(), rows, k, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    qt_cpu = qt.cpu()
    del q_gpu, qt, q_out
    return qt_cpu, s_out

@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False

    reader = ShardReader(SRC_DIR)
    calib_ids = build_or_load_calib(n_seq=32, seq_len=1024)
    n_seq, seq_len = int(calib_ids.size(0)), int(calib_ids.size(1))
    micro_bs = 2
    print(f"=== Qwen3.5-27B 2.5-bit Bitshift Trellis + Block-LDLQ Quantization ===", flush=True)
    print(f"Calib: {n_seq}x{seq_len} = {n_seq*seq_len:,} WikiText-2 tokens | Output: {OUT_DIR}", flush=True)

    cfg = Qwen3_5TextConfig(**json.loads((SRC_DIR / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)
    rotary_emb = Qwen3_5TextRotaryEmbedding(cfg).to("cuda")

    # 1. Save lossless FP16 embed_tokens for CPU-RAM zero-VRAM lookup!
    emb_file = OUT_DIR / "embed_tokens_fp16.safetensors"
    w_emb = reader.get("model.language_model.embed_tokens.weight", device="cpu")
    if not emb_file.exists():
        print("[Embed] Saving lossless FP16 embed_tokens (for 0-VRAM CPU lookup)...", flush=True)
        save_file({"embed_tokens.weight": w_emb.to(torch.float16).contiguous()}, str(emb_file))

    # Check if resuming from a saved X_calib checkpoint!
    ckpt_meta = OUT_DIR / "resume_state.json"
    ckpt_x = OUT_DIR / "resume_x_calib.pt"
    start_layer = 0
    if ckpt_meta.exists() and ckpt_x.exists():
        start_layer = int(json.loads(ckpt_meta.read_text())["next_layer"])
        X_curr = torch.load(ckpt_x)
        print(f"[RESUME] Resuming cleanly from Layer {start_layer:02d}/63!", flush=True)
    else:
        X_curr = torch.nn.functional.embedding(calib_ids, w_emb)  # [32, 1024, 5120] BF16 CPU (~320 MB)
    del w_emb
    gc.collect()

    # Precompute RoPE & masks
    dummy = torch.empty((micro_bs, seq_len, cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
    pos_4 = torch.arange(seq_len, device="cuda").view(1, 1, -1).expand(4, micro_bs, -1)
    text_pos, pos_3 = pos_4[0], pos_4[1:]
    pos_emb = rotary_emb(dummy, pos_3)
    mk = {"config": cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": text_pos}
    masks = {"full_attention": create_causal_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    del dummy

    def make_h_hook(H_acc: torch.Tensor, counter: list[int]):
        k = H_acc.size(0)
        groups = k // 128
        def hook(_mod, inp):
            x = inp[0].detach().reshape(-1, k).float()
            xh = torch.matmul(x.view(-1, groups, 128), H128).view(-1, k)
            H_acc.add_(torch.matmul(xh.T, xh).double())
            counter[0] += x.size(0)
        return hook

    # 2. Sequential 64-layer quantization with per-layer checkpointing & strict <8 GB VRAM!
    for i in range(start_layer, 64):
        tl = time.perf_counter()
        layer = model.model.layers[i]
        lp = f"model.language_model.layers.{i}"
        is_linear = (layer.block_type == "linear_attention")
        attn_mask = masks[layer.block_type]

        st = {}
        layer_out = {}
        for name in layer.state_dict().keys():
            sname = f"{lp}.{name}"
            t = reader.get(sname, device="cuda")
            st[name] = t
            if not (t.ndim == 2 and t.size(0) >= 32 and t.size(1) >= 256 and t.size(0) % 16 == 0 and t.size(1) % 256 == 0):
                layer_out[f"raw::{sname}"] = t.cpu().contiguous()
        layer.load_state_dict(st, strict=True, assign=True)
        del st

        # Collect 4 exact Hadamard Hessians
        H_ai = torch.zeros((5120, 5120), device="cuda", dtype=torch.float64)
        H_ao = torch.zeros((6144, 6144), device="cuda", dtype=torch.float64)
        H_mi = torch.zeros((5120, 5120), device="cuda", dtype=torch.float64)
        H_di = torch.zeros((17408, 17408), device="cuda", dtype=torch.float64)
        c1, c2, c3, c4 = [0], [0], [0], [0]

        hooks = []
        if is_linear:
            hooks.append(layer.linear_attn.in_proj_qkv.register_forward_pre_hook(make_h_hook(H_ai, c1)))
            hooks.append(layer.linear_attn.out_proj.register_forward_pre_hook(make_h_hook(H_ao, c2)))
        else:
            hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(make_h_hook(H_ai, c1)))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_h_hook(H_ao, c2)))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(make_h_hook(H_mi, c3)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_h_hook(H_di, c4)))

        for b0 in range(0, n_seq, micro_bs):
            xb = X_curr[b0:b0 + micro_bs].cuda()
            _ = layer(xb, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_3)
            del xb
        for h in hooks:
            h.remove()

        # Move huge H_di (2.42 GB) to CPU briefly while quantizing attn & gate_up -> keeps VRAM super low!
        H_ai /= max(1, c1[0]); H_ao /= max(1, c2[0]); H_mi /= max(1, c3[0]); H_di /= max(1, c4[0])
        H_di_cpu = H_di.cpu()
        del H_di
        torch.cuda.empty_cache()

        # (A) Attention input projections
        Hinv, hd, dead = prepare_hinv(H_ai, 0.02)
        H_f32 = H_ai.float() if i in (0, 3) else None
        del H_ai
        if is_linear:
            wq, wz = layer.linear_attn.in_proj_qkv.weight.data, layer.linear_attn.in_proj_z.weight.data
            qu4, qu1, sf, wh, err_ai = quantize_t2p5_ldlq(torch.cat([wq, wz], dim=0), Hinv, hd, dead, H_orig_f32=H_f32)
            layer_out[f"{lp}.linear_attn.in_proj_qkvz.t_u4"] = qu4
            layer_out[f"{lp}.linear_attn.in_proj_qkvz.t_u1"] = qu1
            layer_out[f"{lp}.linear_attn.in_proj_qkvz.t_s"]  = sf
            wq.copy_(wh[:wq.size(0)]); wz.copy_(wh[wq.size(0):]); del wh

            wb, wa = layer.linear_attn.in_proj_b.weight.data, layer.linear_attn.in_proj_a.weight.data
            qu4, qu1, sf, wh, _ = quantize_t2p5_ldlq(torch.cat([wb, wa], dim=0), Hinv, hd, dead)
            layer_out[f"{lp}.linear_attn.in_proj_ba.t_u4"] = qu4
            layer_out[f"{lp}.linear_attn.in_proj_ba.t_u1"] = qu1
            layer_out[f"{lp}.linear_attn.in_proj_ba.t_s"]  = sf
            wb.copy_(wh[:wb.size(0)]); wa.copy_(wh[wb.size(0):]); del wh
        else:
            wq, wk, wv = layer.self_attn.q_proj.weight.data, layer.self_attn.k_proj.weight.data, layer.self_attn.v_proj.weight.data
            qu4, qu1, sf, wh, err_ai = quantize_t2p5_ldlq(torch.cat([wq, wk, wv], dim=0), Hinv, hd, dead, H_orig_f32=H_f32)
            layer_out[f"{lp}.self_attn.qkv_proj.t_u4"] = qu4
            layer_out[f"{lp}.self_attn.qkv_proj.t_u1"] = qu1
            layer_out[f"{lp}.self_attn.qkv_proj.t_s"]  = sf
            nq, nk = wq.size(0), wk.size(0)
            wq.copy_(wh[:nq]); wk.copy_(wh[nq:nq+nk]); wv.copy_(wh[nq+nk:]); del wh
        del Hinv, hd, dead, H_f32

        # (B) Attention output projection [5120, 6144]
        Hinv, hd, dead = prepare_hinv(H_ao, 0.02); del H_ao
        wo = layer.linear_attn.out_proj.weight.data if is_linear else layer.self_attn.o_proj.weight.data
        qu4, qu1, sf, wh, _ = quantize_t2p5_ldlq(wo, Hinv, hd, dead)
        ok_key = f"{lp}.linear_attn.out_proj" if is_linear else f"{lp}.self_attn.o_proj"
        layer_out[f"{ok_key}.t_u4"] = qu4; layer_out[f"{ok_key}.t_u1"] = qu1; layer_out[f"{ok_key}.t_s"] = sf
        wo.copy_(wh); del wh, Hinv, hd, dead

        # (C) MLP gate_up_proj [34816, 5120]
        Hinv, hd, dead = prepare_hinv(H_mi, 0.02); del H_mi
        wg, wu = layer.mlp.gate_proj.weight.data, layer.mlp.up_proj.weight.data
        qu4, qu1, sf, wh, _ = quantize_t2p5_ldlq(torch.cat([wg, wu], dim=0), Hinv, hd, dead)
        layer_out[f"{lp}.mlp.gate_up_proj.t_u4"] = qu4
        layer_out[f"{lp}.mlp.gate_up_proj.t_u1"] = qu1
        layer_out[f"{lp}.mlp.gate_up_proj.t_s"]  = sf
        wg.copy_(wh[:wg.size(0)]); wu.copy_(wh[wg.size(0):]); del wh, Hinv, hd, dead

        # (D) MLP down_proj [5120, 17408] — solve 17408x17408 FP64 Cholesky cleanly!
        torch.cuda.empty_cache()
        H_di = H_di_cpu.cuda()
        del H_di_cpu
        Hinv, hd, dead = prepare_hinv(H_di, 0.02)
        H_f32 = H_di.float() if i in (0, 3) else None
        del H_di
        torch.cuda.empty_cache()
        wd = layer.mlp.down_proj.weight.data
        qu4, qu1, sf, wh, err_di = quantize_t2p5_ldlq(wd, Hinv, hd, dead, H_orig_f32=H_f32)
        layer_out[f"{lp}.mlp.down_proj.t_u4"] = qu4
        layer_out[f"{lp}.mlp.down_proj.t_u1"] = qu1
        layer_out[f"{lp}.mlp.down_proj.t_s"]  = sf
        wd.copy_(wh); del wh, Hinv, hd, dead, H_f32

        # Save quantized layer i immediately to disk!
        save_file(layer_out, str(LAYERS_DIR / f"layer_{i:02d}.safetensors"))
        del layer_out

        # Pass 2: True sequential propagation through quantized layer i!
        for b0 in range(0, n_seq, micro_bs):
            xb = X_curr[b0:b0 + micro_bs].cuda()
            X_curr[b0:b0 + micro_bs] = layer(xb, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_3).cpu()
            del xb

        layer.to("meta")
        torch.cuda.empty_cache()

        # Save resume checkpoint every 4 layers
        if (i + 1) % 4 == 0 or i == 63:
            torch.save(X_curr, ckpt_x)
            ckpt_meta.write_text(json.dumps({"next_layer": i + 1}))

        extra = f" | attn_in_err={err_ai:.1f}% down_err={err_di:.1f}%" if err_ai is not None else ""
        print(f"Layer {i:02d}/63 ({'GDN ' if is_linear else 'ATTN'}) {time.perf_counter()-tl:.1f}s (tot {(time.perf_counter()-t0)/60:.1f}m){extra}", flush=True)

    # 3. Final RMSNorm + 4.125-bit H4-G128-GPTQ on lm_head [248320, 5120]!
    print("[lm_head] Computing final 5120x5120 Hadamard Hessian & H4-G128-GPTQ...", flush=True)
    norm_w = reader.get("model.language_model.norm.weight", device="cuda")
    model.model.norm.load_state_dict({"weight": norm_w}, strict=True, assign=True)
    H_head = torch.zeros((5120, 5120), device="cuda", dtype=torch.float64)
    c_h = 0
    for b0 in range(0, n_seq, micro_bs):
        hb = model.model.norm(X_curr[b0:b0 + micro_bs].cuda()).reshape(-1, 5120).float()
        xh = torch.matmul(hb.view(-1, 40, 128), H128).view(-1, 5120)
        H_head.add_(torch.matmul(xh.T, xh).double())
        c_h += hb.size(0)
        del hb, xh
    H_head /= max(1, c_h)
    del X_curr
    gc.collect()

    Hinv_h, hd_h, dead_h = prepare_hinv(H_head, 0.01)
    del H_head
    w_head = reader.get("lm_head.weight", device="cpu")
    qt_h, sf_h = quantize_lm_head_h4_gptq(w_head, Hinv_h, hd_h, dead_h)
    save_file({
        "lm_head.h4_qt": qt_h,
        "lm_head.h4_s": sf_h,
        "raw::model.language_model.norm.weight": norm_w.cpu().contiguous(),
    }, str(OUT_DIR / "lm_head_h4.safetensors"))
    del w_head, qt_h, sf_h, Hinv_h, hd_h, dead_h
    reader.close()

    # Cleanup temp resume files
    if ckpt_x.exists(): ckpt_x.unlink()
    if ckpt_meta.exists(): ckpt_meta.unlink()

    # Compute exact total GPU-resident bytes
    gpu_bytes = sum(f.stat().st_size for f in LAYERS_DIR.glob("*.safetensors")) + (OUT_DIR / "lm_head_h4.safetensors").stat().st_size
    meta = dict(
        model="Qwen3.5-27B",
        quant_method="Native64_RouteB_T2p5_IH_256state_BlockLDLQ",
        decoder_bits_per_weight=2.625,
        lm_head_bits_per_weight=4.125,
        embed_tokens_mode="CPU_FP16_LOSSLESS_ZERO_VRAM",
        gpu_resident_bytes=gpu_bytes,
        gpu_resident_gib=round(gpu_bytes / (1024**3), 3),
        elapsed_min=round((time.perf_counter() - t0) / 60.0, 2),
    )
    (OUT_DIR / "t2p5_meta.json").write_text(json.dumps(meta, indent=2))
    print("\n=== QWEN3.5-27B 2.5-BIT QUANTIZATION COMPLETE ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()
