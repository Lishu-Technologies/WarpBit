import os
import ctypes, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

CFG_DIR = Path(os.environ.get("N64_CFG_DIR", "./models/Qwen3.5-9B"))
SHARD_DIR = Path(os.environ.get("N64_SHARD_DIR", "/mnt/d/aliyun"))
OUT_DIR = Path(os.environ.get("N64_OUT_DIR", "./Qwen3.5-9B-H4-G128"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

lib = ctypes.CDLL(os.environ.get("N64_H4_LIB", str(Path(__file__).resolve().parent.parent / "csrc" / "libh4_kernels.so")))
lib.launch_h4_pack_tiled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

def make_hadamard(n: int, device="cuda") -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.size(0) < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

H128 = make_hadamard(128, "cuda")  # exact orthogonal normalized H_128

def quantize_g128_mse(w_2d: torch.Tensor, use_hadamard: bool, chunk_rows: int = 8192):
    """Exact Block-128 FWHT + per-group MSE-optimal clipping symmetric INT4 [-8..7]."""
    rows, k = int(w_2d.size(0)), int(w_2d.size(1))
    assert rows % 16 == 0 and k % 128 == 0, f"Bad shape {(rows, k)}"
    groups = k // 128
    q_out = torch.empty((rows, k), device="cpu", dtype=torch.int8)
    s_out = torch.empty((rows, groups), device="cpu", dtype=torch.float16)
    sq_err_sum = 0.0
    sq_ref_sum = 0.0
    ratios = (0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00)

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        wc = w_2d[r0:r1].to(device="cuda", dtype=torch.float32)
        vg = wc.view(-1, groups, 128)
        if use_hadamard:
            vg = torch.matmul(vg, H128)  # right-multiply each 128-block by H_128
        sq_ref_sum += float((vg * vg).sum().item())
        amax = vg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)  # [rc, groups, 1]

        best_mse = torch.full((r1 - r0, groups), float("inf"), device="cuda", dtype=torch.float32)
        best_s = torch.empty((r1 - r0, groups), device="cuda", dtype=torch.float16)
        best_q = torch.empty((r1 - r0, groups, 128), device="cuda", dtype=torch.int8)

        for alpha in ratios:
            sc_f16 = (amax * (alpha / 7.5)).to(torch.float16)
            sc_f32 = sc_f16.to(torch.float32).clamp(min=1e-7)
            q_cand = torch.clamp(torch.round(vg / sc_f32), -8.0, 7.0)
            diff = vg - q_cand * sc_f32
            mse = (diff * diff).sum(dim=-1)
            mask = mse < best_mse
            best_mse = torch.where(mask, mse, best_mse)
            best_s = torch.where(mask, sc_f16.squeeze(-1), best_s)
            best_q = torch.where(mask.unsqueeze(-1), q_cand.to(torch.int8), best_q)

        sq_err_sum += float(best_mse.sum().item())
        q_out[r0:r1] = best_q.view(r1 - r0, k).cpu()
        s_out[r0:r1] = best_s.cpu()

    rmse = math.sqrt(sq_err_sum / max(1e-12, sq_ref_sum))
    return q_out, s_out, rmse

def pack_row_nibbles_cpu(q_i8: torch.Tensor) -> torch.Tensor:
    u = (q_i8.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    return (lo | (hi << 4)).contiguous()

def pack_tiled_gpu(q_i8_cpu: torch.Tensor) -> torch.Tensor:
    rows, k = int(q_i8_cpu.size(0)), int(q_i8_cpu.size(1))
    q_gpu = q_i8_cpu.cuda().contiguous()
    qt = torch.empty((rows // 16, k // 128, 2, 32, 4), device="cuda", dtype=torch.int32)
    lib.launch_h4_pack_tiled(q_gpu.data_ptr(), qt.data_ptr(), rows, k, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return qt.cpu()

t_start = time.perf_counter()
idx = json.loads((CFG_DIR / "model.safetensors.index.json").read_text())
wm = idx["weight_map"]

# Group tensors by source shard to read each safetensors shard once
by_shard: dict[str, list[str]] = {}
for name, shard in wm.items():
    if "visual" in name or name.startswith("mtp."):
        continue
    by_shard.setdefault(shard, []).append(name)

# Collect raw BF16 weights into CPU dict only for fused groups, quantize & immediately drop BF16!
# Even better: load all LM tensors per shard, quantize standalone ones immediately, keep only pairs needed for fusion
FUSE_SPECS = {}
for i in range(32):
    lp = f"model.language_model.layers.{i}"
    FUSE_SPECS[f"{lp}.mlp.gate_up_proj"] = [f"{lp}.mlp.gate_proj.weight", f"{lp}.mlp.up_proj.weight"]
    if (i + 1) % 4 != 0:
        FUSE_SPECS[f"{lp}.linear_attn.in_proj_qkvz"] = [f"{lp}.linear_attn.in_proj_qkv.weight", f"{lp}.linear_attn.in_proj_z.weight"]
        FUSE_SPECS[f"{lp}.linear_attn.in_proj_ba"] = [f"{lp}.linear_attn.in_proj_b.weight", f"{lp}.linear_attn.in_proj_a.weight"]
    else:
        FUSE_SPECS[f"{lp}.self_attn.qkv_proj"] = [f"{lp}.self_attn.q_proj.weight", f"{lp}.self_attn.k_proj.weight", f"{lp}.self_attn.v_proj.weight"]

fused_members = {m for ms in FUSE_SPECS.values() for m in ms}
pending_fuse: dict[str, torch.Tensor] = {}

out_tensors: dict[str, torch.Tensor] = {}
rmse_log: list[tuple[str, float, int]] = []
total_q_bytes = 0

def process_linear(key: str, w: torch.Tensor, use_hadamard: bool, tiled: bool):
    global total_q_bytes
    q_i8, s_f16, rmse = quantize_g128_mse(w, use_hadamard=use_hadamard)
    if tiled:
        qt = pack_tiled_gpu(q_i8)
        out_tensors[f"{key}.h4_qt"] = qt
        total_q_bytes += qt.numel() * 4 + s_f16.numel() * 2
    else:
        qr = pack_row_nibbles_cpu(q_i8)
        out_tensors[f"{key}.h4_qr"] = qr
        total_q_bytes += qr.numel() + s_f16.numel() * 2
    out_tensors[f"{key}.h4_s"] = s_f16
    rmse_log.append((key, rmse, w.numel()))

for shard, names in sorted(by_shard.items()):
    print(f"Processing shard {shard} ({len(names)} LM tensors)...", flush=True)
    with safe_open(SHARD_DIR / shard, framework="pt", device="cpu") as f:
        for name in names:
            t = f.get_tensor(name)
            if name in fused_members:
                pending_fuse[name] = t
            elif name == "model.language_model.embed_tokens.weight":
                process_linear("embed_tokens", t, use_hadamard=False, tiled=False)
                print(f"  embed_tokens rmse={rmse_log[-1][1]*100:.2f}%", flush=True)
            elif name == "lm_head.weight":
                process_linear("lm_head", t, use_hadamard=True, tiled=True)
                print(f"  lm_head (H4-FWHT) rmse={rmse_log[-1][1]*100:.2f}%", flush=True)
            elif t.ndim == 2 and t.size(0) >= 32 and t.size(1) >= 128 and (t.size(0) % 16 == 0) and (t.size(1) % 128 == 0):
                key = name.replace(".weight", "")
                process_linear(key, t, use_hadamard=True, tiled=True)
            else:
                out_tensors[f"raw::{name}"] = t.contiguous()

    # Quantize any fused group whose members are all loaded
    for fkey, members in list(FUSE_SPECS.items()):
        if all(m in pending_fuse for m in members):
            w_cat = torch.cat([pending_fuse.pop(m) for m in members], dim=0)
            process_linear(fkey, w_cat, use_hadamard=True, tiled=True)
            del w_cat
            del FUSE_SPECS[fkey]

assert not FUSE_SPECS, f"Unresolved fuse specs: {list(FUSE_SPECS.keys())[:5]}"

# Save cleanly in 2 shards (~2.3 GB each) so loading is super fast
keys = sorted(out_tensors.keys())
mid = len(keys) // 2
shard1 = {k: out_tensors[k] for k in keys[:mid]}
shard2 = {k: out_tensors[k] for k in keys[mid:]}
save_file(shard1, str(OUT_DIR / "h4_part1.safetensors"))
save_file(shard2, str(OUT_DIR / "h4_part2.safetensors"))

mean_rmse = sum(r * n for _, r, n in rmse_log) / sum(n for _, _, n in rmse_log)
meta = dict(
    quant_method="Native64_V2_H4_G128_FWHT_MSE",
    bits_per_weight=4.125,
    total_quant_bytes=total_q_bytes,
    weighted_mean_rmse_pct=round(mean_rmse * 100.0, 4),
    elapsed_s=round(time.perf_counter() - t_start, 2),
    num_quant_groups=len(rmse_log),
    lm_head_rmse_pct=round([r for k, r, _ in rmse_log if k == "lm_head"][0] * 100.0, 4),
    embed_rmse_pct=round([r for k, r, _ in rmse_log if k == "embed_tokens"][0] * 100.0, 4),
)
(OUT_DIR / "h4_meta.json").write_text(json.dumps(meta, indent=2))
print("\n=== QUANTIZATION COMPLETE ===", flush=True)
print(json.dumps(meta, indent=2), flush=True)
