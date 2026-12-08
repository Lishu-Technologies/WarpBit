import os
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

CFG_DIR = Path(os.environ.get("N64_CFG_DIR", "./models/Qwen3.5-9B"))
SHARD_DIR = Path(os.environ.get("N64_SHARD_DIR", "/mnt/d/aliyun"))
CALIB_PATH = Path(os.environ.get("N64_CALIB_PT", "./calib_wt2_96x1024.pt"))
OUT_DIR = Path(os.environ.get("N64_OUT_DIR", "./Qwen3.5-9B-H4-G128-GPTQ"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

lib = ctypes.CDLL(os.environ.get("N64_H4_LIB", str(Path(__file__).resolve().parent.parent / "csrc" / "libh4_kernels.so")))
lib.launch_h4_pack_tiled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def make_hadamard(n: int, device="cuda") -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

H128 = make_hadamard(128, "cuda")  # exact orthogonal normalized H_128

class ShardReader:
    def __init__(self, cfg_dir: Path, shard_dir: Path):
        self.wm = json.loads((cfg_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.shard_dir = shard_dir
        self._handles = {}

    def get(self, name: str, device="cpu") -> torch.Tensor:
        shard = self.wm[name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(self.shard_dir / shard, framework="pt", device="cpu")
        t = self._handles[shard].get_tensor(name)
        return t.to(device) if device != "cpu" else t

    def close(self):
        self._handles.clear()

def pack_row_nibbles_cpu(q_i8: torch.Tensor) -> torch.Tensor:
    u = (q_i8.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()

def pack_tiled_gpu(q_i8_cpu: torch.Tensor) -> torch.Tensor:
    rows, k = int(q_i8_cpu.size(0)), int(q_i8_cpu.size(1))
    q_gpu = q_i8_cpu.cuda().contiguous()
    qt = torch.empty((rows // 16, k // 128, 2, 32, 4), device="cuda", dtype=torch.int32)
    lib.launch_h4_pack_tiled(q_gpu.data_ptr(), qt.data_ptr(), rows, k, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    out = qt.cpu()
    del q_gpu, qt
    return out

def quantize_embed_g128(w_2d: torch.Tensor, chunk_rows: int = 8192):
    rows, k = int(w_2d.size(0)), int(w_2d.size(1))
    groups = k // 128
    q_out = torch.empty((rows, k), device="cpu", dtype=torch.int8)
    s_out = torch.empty((rows, groups), device="cpu", dtype=torch.float16)
    w_hat_out = torch.empty((rows, k), device="cpu", dtype=torch.bfloat16)
    ratios = [0.60 + 0.02 * i for i in range(21)]
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        vg = w_2d[r0:r1].to(device="cuda", dtype=torch.float32).view(-1, groups, 128)
        amax = vg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        best_mse = torch.full((r1 - r0, groups), float("inf"), device="cuda", dtype=torch.float32)
        best_s = torch.empty((r1 - r0, groups), device="cuda", dtype=torch.float16)
        best_q = torch.empty((r1 - r0, groups, 128), device="cuda", dtype=torch.int8)
        for alpha in ratios:
            sc_f16 = (amax * (alpha / 7.5)).to(torch.float16)
            sc_f32 = sc_f16.to(torch.float32).clamp(min=1e-7)
            qc = torch.clamp(torch.round(vg / sc_f32), -8.0, 7.0)
            mse = (vg - qc * sc_f32).square().sum(dim=-1)
            mask = mse < best_mse
            best_mse = torch.where(mask, mse, best_mse)
            best_s = torch.where(mask, sc_f16.squeeze(-1), best_s)
            best_q = torch.where(mask.unsqueeze(-1), qc.to(torch.int8), best_q)
        q_out[r0:r1] = best_q.view(r1 - r0, k).cpu()
        s_out[r0:r1] = best_s.cpu()
        wh = (best_q.float() * best_s.float().unsqueeze(-1)).view(r1 - r0, k).to(torch.bfloat16)
        w_hat_out[r0:r1] = wh.cpu()
    return q_out, s_out, w_hat_out

def prepare_hinv(H_f64: torch.Tensor, damp_perc: float = 0.01):
    """Compute exact GPTQ Cholesky inverse factor Hinv (upper triangular) in FP64 -> FP32."""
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
    # Retry with escalating damping if ever numerically tight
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
def gptq_h4_g128(
    W_bf16: torch.Tensor,
    Hinv_u: torch.Tensor,
    h_diag_f32: torch.Tensor,
    dead: torch.Tensor,
    H_orig_f32: torch.Tensor | None = None,
    chunk_rows: int = 16384,
    return_w_hat: bool = True,
):
    """Exact Block-128 Hadamard-Domain GPTQ with Hessian-weighted MSE clipping per G128 group."""
    rows, k = int(W_bf16.size(0)), int(W_bf16.size(1))
    assert rows % 16 == 0 and k % 128 == 0
    groups = k // 128
    q_out = torch.empty((rows, k), device="cpu", dtype=torch.int8)
    s_out = torch.empty((rows, groups), device="cpu", dtype=torch.float16)
    w_hat_gpu = torch.empty((rows, k), device="cuda", dtype=torch.bfloat16) if return_w_hat else None

    ratios = [0.64 + 0.02 * i for i in range(19)]  # 0.64 .. 1.00 (19 points)
    rtn_loss_sum = 0.0
    gptq_loss_sum = 0.0
    ref_energy_sum = 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rc = r1 - r0
        # Rotate weights into Block-128 Hadamard space
        W_h = torch.matmul(
            W_bf16[r0:r1].to(device="cuda", dtype=torch.float32).view(rc, groups, 128),
            H128,
        ).view(rc, k).contiguous()
        if dead.any():
            W_h[:, dead] = 0.0

        W_orig_h = W_h.clone() if H_orig_f32 is not None else None
        Q_chunk = torch.empty((rc, k), device="cuda", dtype=torch.int8)
        S_chunk = torch.empty((rc, groups), device="cuda", dtype=torch.float16)
        Wh_hat = torch.empty((rc, k), device="cuda", dtype=torch.float32)

        for g in range(groups):
            c0 = g * 128
            c1 = c0 + 128
            W_blk = W_h[:, c0:c1].clone()
            dw = h_diag_f32[c0:c1].unsqueeze(0)  # [1, 128] Hessian diagonal weighting
            amax = W_blk.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)

            best_wmse = torch.full((rc,), float("inf"), device="cuda", dtype=torch.float32)
            best_s = torch.empty((rc,), device="cuda", dtype=torch.float16)
            for alpha in ratios:
                sc_f16 = (amax * (alpha / 7.5)).to(torch.float16)
                sc_f32 = sc_f16.to(torch.float32).clamp(min=1e-7)
                qc = torch.clamp(torch.round(W_blk / sc_f32), -8.0, 7.0)
                wmse = (dw * (W_blk - qc * sc_f32).square()).sum(dim=1)
                mask = wmse < best_wmse
                best_wmse = torch.where(mask, wmse, best_wmse)
                best_s = torch.where(mask, sc_f16.squeeze(1), best_s)

            S_chunk[:, g] = best_s
            sc = best_s.to(torch.float32).clamp(min=1e-7)
            inv_sc = 1.0 / sc

            # Exact intra-block GPTQ over the 128 columns
            Hinv_blk = Hinv_u[c0:c1, c0:c1]
            Err = torch.empty((rc, 128), device="cuda", dtype=torch.float32)
            for j in range(128):
                w_col = W_blk[:, j]
                d = Hinv_blk[j, j]
                q_col = torch.clamp(torch.round(w_col * inv_sc), -8.0, 7.0)
                Q_chunk[:, c0 + j] = q_col.to(torch.int8)
                q_val = q_col * sc
                Wh_hat[:, c0 + j] = q_val
                err = (w_col - q_val) / d
                Err[:, j] = err
                if j < 127:
                    W_blk[:, j + 1:] -= err.unsqueeze(1) * Hinv_blk[j, j + 1:].unsqueeze(0)

            # Fast GEMM inter-block error propagation to remaining columns
            if c1 < k:
                W_h[:, c1:] -= torch.matmul(Err, Hinv_u[c0:c1, c1:])

        if H_orig_f32 is not None:
            # Measure true Hessian-weighted output reconstruction loss: GPTQ vs RTN
            diff_g = Wh_hat - W_orig_h
            gptq_loss_sum += float((diff_g * torch.matmul(diff_g, H_orig_f32)).sum().item())
            ref_energy_sum += float((W_orig_h * torch.matmul(W_orig_h, H_orig_f32)).sum().item())
            # Quick RTN baseline on W_orig_h for comparison
            vg = W_orig_h.view(rc, groups, 128)
            sc_rtn = (vg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) * (0.86 / 7.5)).to(torch.float16).to(torch.float32).clamp(min=1e-7)
            diff_r = (torch.clamp(torch.round(vg / sc_rtn), -8.0, 7.0) * sc_rtn).view(rc, k) - W_orig_h
            rtn_loss_sum += float((diff_r * torch.matmul(diff_r, H_orig_f32)).sum().item())
            del diff_g, diff_r, W_orig_h

        q_out[r0:r1] = Q_chunk.cpu()
        s_out[r0:r1] = S_chunk.cpu()
        if return_w_hat:
            # Inverse Hadamard back to standard weight space for sequential layer propagation
            w_hat_gpu[r0:r1] = torch.matmul(Wh_hat.view(rc, groups, 128), H128).view(rc, k).to(torch.bfloat16)

        del W_h, Q_chunk, S_chunk, Wh_hat

    stats = None
    if H_orig_f32 is not None and ref_energy_sum > 0:
        stats = (math.sqrt(rtn_loss_sum / ref_energy_sum), math.sqrt(gptq_loss_sum / ref_energy_sum))
    return q_out, s_out, w_hat_gpu, stats

@torch.inference_mode()
def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False

    reader = ShardReader(CFG_DIR, SHARD_DIR)
    calib_ids = torch.load(CALIB_PATH)  # [96, 1024]
    n_seq, seq_len = int(calib_ids.size(0)), int(calib_ids.size(1))
    micro_bs = 4
    print(f"Loaded calibration set: {n_seq}x{seq_len} = {n_seq*seq_len:,} tokens (WikiText-2 train, disjoint from panel.json)", flush=True)

    cfg = Qwen3_5TextConfig(**json.loads((CFG_DIR / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)
    rotary_emb = Qwen3_5TextRotaryEmbedding(cfg).to("cuda")

    out_tensors: dict[str, torch.Tensor] = {}
    total_q_bytes = 0

    # 1. Quantize embed_tokens (4-bit G128 row lookup) and compute initial X_curr on CPU!
    print("[Embed] Quantizing embed_tokens...", flush=True)
    w_emb = reader.get("model.language_model.embed_tokens.weight", device="cpu")
    eq, es, w_emb_hat = quantize_embed_g128(w_emb)
    eq_packed = pack_row_nibbles_cpu(eq)
    out_tensors["embed_tokens.h4_qr"] = eq_packed
    out_tensors["embed_tokens.h4_s"] = es
    total_q_bytes += eq_packed.numel() + es.numel() * 2
    del w_emb, eq

    # Build initial hidden states using the ACTUAL quantized embed_tokens!
    X_curr = torch.nn.functional.embedding(calib_ids, w_emb_hat)  # [96, 1024, 4096] BF16 on CPU (~768 MB)
    del w_emb_hat
    gc.collect()

    # Precompute position_ids, position_embeddings, and masks for micro_bs
    dummy_emb = torch.empty((micro_bs, seq_len, cfg.hidden_size), device="cuda", dtype=torch.bfloat16)
    pos_4 = torch.arange(seq_len, device="cuda").view(1, 1, -1).expand(4, micro_bs, -1)
    text_pos = pos_4[0]
    pos_3 = pos_4[1:]
    pos_emb = rotary_emb(dummy_emb, pos_3)
    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": dummy_emb,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": text_pos,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    del dummy_emb

    # Helper to accumulate Hadamard-space Hessian H += X_h^T @ X_h in FP64
    def make_h_hook(H_acc: torch.Tensor, counter: list[int]):
        k = H_acc.size(0)
        groups = k // 128
        def hook(_mod, inp):
            x = inp[0].detach().reshape(-1, k).float()
            xh = torch.matmul(x.view(-1, groups, 128), H128).view(-1, k)
            H_acc.add_(torch.matmul(xh.T, xh).double())
            counter[0] += x.size(0)
        return hook

    # 2. Sequential layer-by-layer Hadamard-GPTQ across all 32 decoder layers!
    for i in range(32):
        tl = time.perf_counter()
        layer = model.model.layers[i]
        lp = f"model.language_model.layers.{i}"
        is_linear = (layer.block_type == "linear_attention")
        attn_mask = masks[layer.block_type]

        # Load original BF16 weights for layer i ONLY
        st = {}
        raw_save = {}
        for name in layer.state_dict().keys():
            sname = f"{lp}.{name}"
            t = reader.get(sname, device="cuda")
            st[name] = t
            # Save all non-2D/small raw tensors (norms, conv1d, A_log, dt_bias)
            if not (t.ndim == 2 and t.size(0) >= 32 and t.size(1) >= 128 and t.size(0) % 16 == 0 and t.size(1) % 128 == 0):
                raw_save[f"raw::{sname}"] = t.cpu().contiguous()
        layer.load_state_dict(st, strict=True, assign=True)
        out_tensors.update(raw_save)
        del st, raw_save

        # Allocate 4 exact Hadamard-space Hessians for this layer
        H_attn_in = torch.zeros((4096, 4096), device="cuda", dtype=torch.float64)
        H_attn_out = torch.zeros((4096, 4096), device="cuda", dtype=torch.float64)
        H_mlp_in = torch.zeros((4096, 4096), device="cuda", dtype=torch.float64)
        H_down_in = torch.zeros((12288, 12288), device="cuda", dtype=torch.float64)
        c1, c2, c3, c4 = [0], [0], [0], [0]

        hooks = []
        if is_linear:
            hooks.append(layer.linear_attn.in_proj_qkv.register_forward_pre_hook(make_h_hook(H_attn_in, c1)))
            hooks.append(layer.linear_attn.out_proj.register_forward_pre_hook(make_h_hook(H_attn_out, c2)))
        else:
            hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(make_h_hook(H_attn_in, c1)))
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_h_hook(H_attn_out, c2)))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(make_h_hook(H_mlp_in, c3)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_h_hook(H_down_in, c4)))

        # Pass 1: Collect exact Hadamard-space Hessians on current X_curr
        for b0 in range(0, n_seq, micro_bs):
            xb = X_curr[b0:b0 + micro_bs].cuda()
            _ = layer(xb, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_3)
            del xb
        for h in hooks:
            h.remove()

        H_attn_in /= max(1, c1[0])
        H_attn_out /= max(1, c2[0])
        H_mlp_in /= max(1, c3[0])
        H_down_in /= max(1, c4[0])

        # Prepare Cholesky inverses & quantize each fused/standalone linear group!
        # (A) Attention input projections
        Hinv_ai, hd_ai, dead_ai = prepare_hinv(H_attn_in, damp_perc=0.01)
        H_ai_f32 = H_attn_in.float() if (i == 0 or i == 3) else None
        del H_attn_in

        if is_linear:
            # Fused in_proj_qkvz
            w_qkv = layer.linear_attn.in_proj_qkv.weight.data
            w_z = layer.linear_attn.in_proj_z.weight.data
            w_cat = torch.cat([w_qkv, w_z], dim=0)
            q_i8, s_f16, wh, st_ai = gptq_h4_g128(w_cat, Hinv_ai, hd_ai, dead_ai, H_orig_f32=H_ai_f32)
            qt = pack_tiled_gpu(q_i8)
            out_tensors[f"{lp}.linear_attn.in_proj_qkvz.h4_qt"] = qt
            out_tensors[f"{lp}.linear_attn.in_proj_qkvz.h4_s"] = s_f16
            total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
            n_qkv = w_qkv.size(0)
            layer.linear_attn.in_proj_qkv.weight.data.copy_(wh[:n_qkv])
            layer.linear_attn.in_proj_z.weight.data.copy_(wh[n_qkv:])
            del w_cat, q_i8, wh

            # Fused in_proj_ba
            w_b = layer.linear_attn.in_proj_b.weight.data
            w_a = layer.linear_attn.in_proj_a.weight.data
            w_cat = torch.cat([w_b, w_a], dim=0)
            q_i8, s_f16, wh, _ = gptq_h4_g128(w_cat, Hinv_ai, hd_ai, dead_ai)
            qt = pack_tiled_gpu(q_i8)
            out_tensors[f"{lp}.linear_attn.in_proj_ba.h4_qt"] = qt
            out_tensors[f"{lp}.linear_attn.in_proj_ba.h4_s"] = s_f16
            total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
            n_b = w_b.size(0)
            layer.linear_attn.in_proj_b.weight.data.copy_(wh[:n_b])
            layer.linear_attn.in_proj_a.weight.data.copy_(wh[n_b:])
            del w_cat, q_i8, wh
        else:
            # Fused qkv_proj
            w_q = layer.self_attn.q_proj.weight.data
            w_k = layer.self_attn.k_proj.weight.data
            w_v = layer.self_attn.v_proj.weight.data
            w_cat = torch.cat([w_q, w_k, w_v], dim=0)
            q_i8, s_f16, wh, st_ai = gptq_h4_g128(w_cat, Hinv_ai, hd_ai, dead_ai, H_orig_f32=H_ai_f32)
            qt = pack_tiled_gpu(q_i8)
            out_tensors[f"{lp}.self_attn.qkv_proj.h4_qt"] = qt
            out_tensors[f"{lp}.self_attn.qkv_proj.h4_s"] = s_f16
            total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
            nq, nk = w_q.size(0), w_k.size(0)
            layer.self_attn.q_proj.weight.data.copy_(wh[:nq])
            layer.self_attn.k_proj.weight.data.copy_(wh[nq:nq + nk])
            layer.self_attn.v_proj.weight.data.copy_(wh[nq + nk:])
            del w_cat, q_i8, wh
        del Hinv_ai, hd_ai, dead_ai, H_ai_f32

        # (B) Attention output projection
        Hinv_ao, hd_ao, dead_ao = prepare_hinv(H_attn_out, damp_perc=0.01)
        del H_attn_out
        if is_linear:
            w_o = layer.linear_attn.out_proj.weight.data
            q_i8, s_f16, wh, _ = gptq_h4_g128(w_o, Hinv_ao, hd_ao, dead_ao)
            qt = pack_tiled_gpu(q_i8)
            out_tensors[f"{lp}.linear_attn.out_proj.h4_qt"] = qt
            out_tensors[f"{lp}.linear_attn.out_proj.h4_s"] = s_f16
            total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
            layer.linear_attn.out_proj.weight.data.copy_(wh)
        else:
            w_o = layer.self_attn.o_proj.weight.data
            q_i8, s_f16, wh, _ = gptq_h4_g128(w_o, Hinv_ao, hd_ao, dead_ao)
            qt = pack_tiled_gpu(q_i8)
            out_tensors[f"{lp}.self_attn.o_proj.h4_qt"] = qt
            out_tensors[f"{lp}.self_attn.o_proj.h4_s"] = s_f16
            total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
            layer.self_attn.o_proj.weight.data.copy_(wh)
        del Hinv_ao, hd_ao, dead_ao, q_i8, wh

        # (C) MLP gate_up_proj
        Hinv_mi, hd_mi, dead_mi = prepare_hinv(H_mlp_in, damp_perc=0.01)
        del H_mlp_in
        w_g = layer.mlp.gate_proj.weight.data
        w_u = layer.mlp.up_proj.weight.data
        w_cat = torch.cat([w_g, w_u], dim=0)
        q_i8, s_f16, wh, _ = gptq_h4_g128(w_cat, Hinv_mi, hd_mi, dead_mi)
        qt = pack_tiled_gpu(q_i8)
        out_tensors[f"{lp}.mlp.gate_up_proj.h4_qt"] = qt
        out_tensors[f"{lp}.mlp.gate_up_proj.h4_s"] = s_f16
        total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
        ng = w_g.size(0)
        layer.mlp.gate_proj.weight.data.copy_(wh[:ng])
        layer.mlp.up_proj.weight.data.copy_(wh[ng:])
        del Hinv_mi, hd_mi, dead_mi, w_cat, q_i8, wh

        # (D) MLP down_proj (12288x12288 Hessian!)
        Hinv_di, hd_di, dead_di = prepare_hinv(H_down_in, damp_perc=0.01)
        H_di_f32 = H_down_in.float() if (i == 0 or i == 3) else None
        del H_down_in
        w_d = layer.mlp.down_proj.weight.data
        q_i8, s_f16, wh, st_di = gptq_h4_g128(w_d, Hinv_di, hd_di, dead_di, H_orig_f32=H_di_f32)
        qt = pack_tiled_gpu(q_i8)
        out_tensors[f"{lp}.mlp.down_proj.h4_qt"] = qt
        out_tensors[f"{lp}.mlp.down_proj.h4_s"] = s_f16
        total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
        layer.mlp.down_proj.weight.data.copy_(wh)
        del Hinv_di, hd_di, dead_di, H_di_f32, q_i8, wh

        # Pass 2: True sequential GPTQ propagation through QUANTIZED layer i!
        for b0 in range(0, n_seq, micro_bs):
            xb = X_curr[b0:b0 + micro_bs].cuda()
            yb = layer(xb, position_embeddings=pos_emb, attention_mask=attn_mask, position_ids=pos_3)
            X_curr[b0:b0 + micro_bs] = yb.cpu()
            del xb, yb

        layer.to("meta")
        torch.cuda.empty_cache()
        extra = ""
        if st_ai is not None and st_di is not None:
            extra = f" | attn_in out-err RTN={st_ai[0]*100:.2f}%->GPTQ={st_ai[1]*100:.2f}% | down out-err RTN={st_di[0]*100:.2f}%->GPTQ={st_di[1]*100:.2f}%"
        print(f"Layer {i:02d}/31 ({'GDN ' if is_linear else 'ATTN'}) done in {time.perf_counter()-tl:.1f}s (total {time.perf_counter()-t0:.1f}s){extra}", flush=True)

    # 3. Final RMSNorm + Hadamard-GPTQ on lm_head!
    print("[lm_head] Computing final norm & 4096x4096 Hadamard Hessian...", flush=True)
    norm_w = reader.get("model.language_model.norm.weight", device="cuda")
    out_tensors["raw::model.language_model.norm.weight"] = norm_w.cpu().contiguous()
    model.model.norm.load_state_dict({"weight": norm_w}, strict=True, assign=True)

    H_head = torch.zeros((4096, 4096), device="cuda", dtype=torch.float64)
    c_head = 0
    for b0 in range(0, n_seq, micro_bs):
        xb = X_curr[b0:b0 + micro_bs].cuda()
        hb = model.model.norm(xb).reshape(-1, 4096).float()
        xh = torch.matmul(hb.view(-1, 32, 128), H128).view(-1, 4096)
        H_head.add_(torch.matmul(xh.T, xh).double())
        c_head += hb.size(0)
        del xb, hb, xh
    H_head /= max(1, c_head)
    del X_curr
    gc.collect()

    Hinv_h, hd_h, dead_h = prepare_hinv(H_head, damp_perc=0.01)
    H_head_f32 = H_head.float()
    del H_head
    w_head = reader.get("lm_head.weight", device="cpu")
    q_i8, s_f16, _, st_h = gptq_h4_g128(w_head, Hinv_h, hd_h, dead_h, H_orig_f32=H_head_f32, chunk_rows=16384, return_w_hat=False)
    qt = pack_tiled_gpu(q_i8)
    out_tensors["lm_head.h4_qt"] = qt
    out_tensors["lm_head.h4_s"] = s_f16
    total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
    print(f"[lm_head] out-err RTN={st_h[0]*100:.2f}% -> GPTQ={st_h[1]*100:.2f}%", flush=True)
    del w_head, q_i8, Hinv_h, hd_h, dead_h, H_head_f32
    reader.close()

    # 4. Save identically formatted 2-shard H4-G128 safetensors (100% drop-in compatible with libh4_kernels.so!)
    keys = sorted(out_tensors.keys())
    mid = len(keys) // 2
    save_file({k: out_tensors[k] for k in keys[:mid]}, str(OUT_DIR / "h4_part1.safetensors"))
    save_file({k: out_tensors[k] for k in keys[mid:]}, str(OUT_DIR / "h4_part2.safetensors"))

    meta = dict(
        quant_method="Native64_V2_H4_G128_FWHT_GPTQ",
        calib_dataset="WikiText-2-raw-v1 train (96x1024 = 98,304 tokens, disjoint from panel.json)",
        bits_per_weight=4.125,
        total_quant_bytes=total_q_bytes,
        elapsed_s=round(time.perf_counter() - t0, 2),
        lm_head_out_err_rtn_pct=round(st_h[0] * 100.0, 3),
        lm_head_out_err_gptq_pct=round(st_h[1] * 100.0, 3),
    )
    (OUT_DIR / "h4_meta.json").write_text(json.dumps(meta, indent=2))
    print("\n=== HADAMARD-GPTQ QUANTIZATION COMPLETE ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

if __name__ == "__main__":
    main()
