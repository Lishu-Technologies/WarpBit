"""Live RTX 3060 12 GB Full-Turbo (FP16-acc + SageAttn + F2-Chirp) Verification
for FLUX.2-dev-WarpBit-T2.5 (32.2B Flagship MMDiT, 8 Double + 48 Single Blocks, 1024x1024).
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from diffusers import Flux2Transformer2DModel

from warpbit.dit import (
    clear_dit_scratch,
    clear_dit_warm_cache,
    load_warpbit_dit_into_module,
    set_dit_fast_fp16_acc,
    warpbit_sage_sdpa_context,
)

CKPT = Path(os.environ.get("FLUX2_CKPT_DIR", "./FLUX.2-dev-WarpBit-T2.5/transformer"))
OUT_JSON = Path(os.environ.get("WARPBIT_OUT_JSON", str(Path(__file__).resolve().parents[1] / "output" / "verify_flux2_dev_rtx3060.json")))


def _cleanup():
    set_dit_fast_fp16_acc(False)
    clear_dit_scratch()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _make_flux2_inputs(device: torch.device, h_lat: int = 64, w_lat: int = 64, txt_len: int = 256):
    """Build exact 1024x1024 (64x64 packed latent grid, 4096 image tokens) inputs for Flux2Transformer2DModel."""
    g = torch.Generator(device="cpu").manual_seed(20261214)
    n_img = h_lat * w_lat  # 4096 tokens for 1024x1024 (patch_size=1 on 128-ch packed latent)
    hidden_states = torch.randn((1, n_img, 128), generator=g, dtype=torch.float32).to(device, dtype=torch.bfloat16)
    encoder_hidden_states = torch.randn((1, txt_len, 15360), generator=g, dtype=torch.float32).to(device, dtype=torch.bfloat16)
    timestep = torch.tensor([0.5], device=device, dtype=torch.bfloat16)
    guidance = torch.tensor([3.5], device=device, dtype=torch.bfloat16)

    # Flux2 uses 4D RoPE axes_dims_rope=[32, 32, 32, 32]: (T, H, W, L)
    # Build (B, S, 4) or (S, 4) depending on Flux2Transformer2DModel forward signature / expectations
    grid_h = torch.arange(h_lat, device=device, dtype=torch.long)
    grid_w = torch.arange(w_lat, device=device, dtype=torch.long)
    hh, ww = torch.meshgrid(grid_h, grid_w, indexing="ij")
    img_ids = torch.stack(
        [
            torch.zeros_like(hh),
            hh,
            ww,
            torch.zeros_like(hh),
        ],
        dim=-1,
    ).reshape(1, n_img, 4)
    txt_ids = torch.zeros((1, txt_len, 4), device=device, dtype=torch.long)
    txt_ids[0, :, 3] = torch.arange(txt_len, device=device, dtype=torch.long)

    return {
        "hidden_states": hidden_states,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": timestep,
        "img_ids": img_ids,
        "txt_ids": txt_ids,
        "guidance": guidance,
        "return_dict": False,
    }


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== FLUX.2-dev-WarpBit-T2.5 Live Verification on {gpu_name} ===", flush=True)
    print("Forward sig:", inspect.signature(Flux2Transformer2DModel.forward), flush=True)

    _cleanup()
    t0 = time.perf_counter()
    model, info = load_warpbit_dit_into_module(
        Flux2Transformer2DModel,
        CKPT,
        device=device,
        raw_dtype=torch.bfloat16,
    )
    load_s = time.perf_counter() - t0
    res_gib = torch.cuda.memory_allocated(device) / 1024**3
    print(f"[LOADED] {load_s:.2f}s | Resident VRAM = {res_gib:.3f} GiB | info = {info}", flush=True)

    def _run(turbo_fp16: bool, use_sage: bool, reps: int = 2):
        clear_dit_warm_cache(model)
        clear_dit_scratch()
        set_dit_fast_fp16_acc(turbo_fp16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp = _make_flux2_inputs(device)
        # Warmup pass
        with warpbit_sage_sdpa_context(enabled=use_sage) as sctx:
            tw0 = time.perf_counter()
            out = model(**inp)[0]
            torch.cuda.synchronize()
            print(f"    warmup done in {time.perf_counter() - tw0:.2f}s | peak={torch.cuda.max_memory_allocated(device)/1024**3:.3f} GiB", flush=True)
            sctx.sage_hits = 0
            sctx.fallback_hits = 0
            times = []
            for ri in range(reps):
                ts = time.perf_counter()
                out = model(**inp)[0]
                torch.cuda.synchronize()
                dt = time.perf_counter() - ts
                times.append(dt)
                print(f"    rep {ri + 1}/{reps}: {dt:.3f}s", flush=True)
            sage_hits = sctx.sage_hits // reps
            fb_hits = sctx.fallback_hits // reps
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
        finite = bool(torch.isfinite(out).all().item())
        return {
            "latency_s": round(sum(times) / len(times), 4),
            "peak_gib": round(peak_gib, 3),
            "sage_hits": int(sage_hits),
            "fallback_hits": int(fb_hits),
            "finite": finite,
            "out_shape": list(out.shape),
            "out_std": round(float(out.float().std().item()), 6),
            "out_cpu": out.detach().float().cpu(),
        }

    print("[RUN 1/2] BF16-acc + PyTorch SDPA (reference) ...", flush=True)
    ref = _run(turbo_fp16=False, use_sage=False, reps=2)
    print(f"  Ref: {ref['latency_s']:.3f}s/pass | Peak {ref['peak_gib']:.3f} GiB | finite={ref['finite']} | std={ref['out_std']}", flush=True)

    print("[RUN 2/2] Full-Turbo (FP16-acc SafeGuard + Pure-Triton SageAttention) ...", flush=True)
    turbo = _run(turbo_fp16=True, use_sage=True, reps=2)
    cos = float(F.cosine_similarity(ref["out_cpu"].flatten(), turbo["out_cpu"].flatten(), dim=0).item())
    speedup = ref["latency_s"] / max(1e-6, turbo["latency_s"])
    print(
        f"  Full-Turbo: {turbo['latency_s']:.3f}s/pass ({speedup:.2f}x) | Peak {turbo['peak_gib']:.3f} GiB | "
        f"sage={turbo['sage_hits']}/{turbo['sage_hits'] + turbo['fallback_hits']} | cos={cos:.6f} | finite={turbo['finite']}",
        flush=True,
    )

    meta = json.loads((CKPT / "warpbit_dit_meta.json").read_text(encoding="utf-8"))
    res = {
        "gpu": gpu_name,
        "model": "FLUX.2-dev-WarpBit-T2.5",
        "resolution": "1024x1024 (4096 img + 256 txt tokens)",
        "orig_bf16_gib": 60.02,
        "quant_gib": meta["total_output_gib"],
        "shrink_x": round(60.02 / meta["total_output_gib"], 2),
        "quantized_ratio_pct": meta["quantized_ratio_pct"],
        "quantized_linear_count": meta["quantized_linear_count"],
        "weighted_mean_rmse_pct": meta["weighted_mean_rmse_pct"],
        "load_s": round(load_s, 2),
        "resident_gib": round(res_gib, 3),
        "bf16_opt_latency_s": ref["latency_s"],
        "bf16_opt_peak_gib": ref["peak_gib"],
        "full_turbo_latency_s": turbo["latency_s"],
        "full_turbo_peak_gib": turbo["peak_gib"],
        "full_turbo_speedup_x": round(speedup, 2),
        "sage_hits": turbo["sage_hits"],
        "sage_total": turbo["sage_hits"] + turbo["fallback_hits"],
        "cos_vs_bf16_opt": round(cos, 6),
        "finite": turbo["finite"] and ref["finite"],
        "out_shape": turbo["out_shape"],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n[VERIFIED JSON]\n" + json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
