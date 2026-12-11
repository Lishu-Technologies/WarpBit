"""Run Wan2.2-T2V-A14B (27B MoE Video DiT) on a single 12GB RTX 3060 with ZERO per-block CPU offloading!

Supports:
  - WarpBit-H4  (4.125-bit): ~7.2 GiB per 14B expert -> 100% resident per stage (1 clean expert swap at boundary)
  - WarpBit-T2.5 (2.625-bit): ~4.8 GiB per 14B expert -> ~9.6 GiB BOTH experts simultaneously resident in 12GB VRAM!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, UMT5EncoderModel

from warpbit.dit import clear_dit_scratch, clear_dit_warm_cache, enable_dit_warm_cache, load_warpbit_dit_into_module


@torch.inference_mode()
def encode_prompt_low_vram(
    base_dir: Path,
    prompt: str,
    negative_prompt: str,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt with UMT5-XXL on CPU (or chunked) and immediately free RAM/VRAM before loading 27B DiT."""
    t0 = time.perf_counter()
    print("[1/4] Encoding text prompt with UMT5-XXL (CPU fp16/bf16, 0 GPU VRAM)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir / "tokenizer"))
    text_encoder = UMT5EncoderModel.from_pretrained(
        str(base_dir / "text_encoder"),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    text_encoder.eval()

    def _encode(text: str) -> torch.Tensor:
        toks = tokenizer(
            [text],
            padding="max_length",
            max_length=512,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        out = text_encoder(input_ids=toks.input_ids, attention_mask=toks.attention_mask).last_hidden_state
        seq_len = int(toks.attention_mask.sum().item())
        emb = out[:, :seq_len]
        if seq_len < 512:
            pad = torch.zeros((1, 512 - seq_len, emb.shape[-1]), dtype=emb.dtype)
            emb = torch.cat([emb, pad], dim=1)
        return emb.to(dtype=dtype)

    pos_emb = _encode(prompt)
    neg_emb = _encode(negative_prompt)

    del text_encoder, tokenizer
    gc.collect()
    print(f"      Text embeddings ready {tuple(pos_emb.shape)} in {time.perf_counter() - t0:.1f}s (text_encoder freed!)", flush=True)
    return pos_emb, neg_emb


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Wan2.2-T2V-A14B (27B MoE) 12GB RTX 3060 Runner via WarpBit-DiT")
    ap.add_argument("--high-ckpt", required=True, help="WarpBit quantized high-noise 14B expert dir")
    ap.add_argument("--low-ckpt", required=True, help="WarpBit quantized low-noise 14B expert dir")
    ap.add_argument("--wan22-cfg-dir", default="/mnt/d/models_dit/Wan2.2-T2V-A14B-BF16")
    ap.add_argument("--shared-assets-dir", default="/mnt/d/antigravity/models_cache/wan21_vace_1_3b_diffusers")
    ap.add_argument("--prompt", default="A cinematic slow-motion close-up of a futuristic cyberpunk woman standing in neon-lit Tokyo rain at night, water droplets reflecting pink and cyan lights on her face, shallow depth of field, 35mm film grain, ultra detailed")
    ap.add_argument("--neg-prompt", default="blurry, distorted, low quality, artifacts, static, overexposed, watermark, text")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance-scale", type=float, default=4.0)
    ap.add_argument("--guidance-scale-2", type=float, default=3.0)
    ap.add_argument("--boundary-ratio", type=float, default=0.875)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dual-resident", action="store_true", help="Keep BOTH 14B experts in 12GB VRAM simultaneously (for T2.5!)")
    ap.add_argument("--warm-cache-mb", type=float, default=0.0, help="Optional VRAM budget (MB) for zero-loss warm weight cache (e.g. 1200)")
    ap.add_argument("--out-mp4", default="/mnt/d/models_dit/wan22_a14b_warpbit_demo.mp4")
    ap.add_argument("--out-json", default="/mnt/d/models_dit/wan22_a14b_warpbit_telemetry.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    wan22_cfg = Path(args.wan22_cfg_dir)
    shared_dir = Path(args.shared_assets_dir)

    pos_emb, neg_emb = encode_prompt_low_vram(shared_dir, args.prompt, args.neg_prompt, dtype=dtype)
    pos_emb = pos_emb.to(device=device, dtype=dtype)
    neg_emb = neg_emb.to(device=device, dtype=dtype)

    scheduler = UniPCMultistepScheduler.from_pretrained(str(wan22_cfg / "scheduler"))
    scheduler.set_timesteps(args.steps, device=device)
    timesteps = scheduler.timesteps
    boundary_timestep = args.boundary_ratio * scheduler.config.num_train_timesteps

    vae_scale_t = 4
    vae_scale_s = 8
    lat_t = (args.num_frames - 1) // vae_scale_t + 1
    lat_h = args.height // vae_scale_s
    lat_w = args.width // vae_scale_s
    gen = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn((1, 16, lat_t, lat_h, lat_w), generator=gen, device=device, dtype=torch.float32)

    torch.cuda.reset_peak_memory_stats(device)
    t_denoise_start = time.perf_counter()

    high_steps = [i for i, t in enumerate(timesteps) if float(t.item()) >= boundary_timestep]
    low_steps = [i for i, t in enumerate(timesteps) if float(t.item()) < boundary_timestep]
    print(f"[2/4] Schedule: {args.steps} steps @ {args.width}x{args.height}x{args.num_frames}f "
          f"(High-Noise: {len(high_steps)} steps, Low-Noise: {len(low_steps)} steps, boundary={boundary_timestep:.1f})", flush=True)

    def run_expert_steps(model: WanTransformer3DModel, step_indices: list[int], cfg_scale: float, label: str) -> list[float]:
        nonlocal latents
        step_times = []
        for idx in step_indices:
            t_step = time.perf_counter()
            t = timesteps[idx]
            ts = t.expand(1)
            lat_in = latents.to(dtype=dtype)

            noise_cond = model(
                hidden_states=lat_in,
                timestep=ts,
                encoder_hidden_states=pos_emb,
                return_dict=False,
            )[0]
            if cfg_scale > 1.0:
                noise_uncond = model(
                    hidden_states=lat_in,
                    timestep=ts,
                    encoder_hidden_states=neg_emb,
                    return_dict=False,
                )[0]
                noise_pred = noise_uncond.float() + cfg_scale * (noise_cond.float() - noise_uncond.float())
            else:
                noise_pred = noise_cond.float()

            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_step
            step_times.append(dt)
            cur_vram = torch.cuda.memory_allocated(device) / 1024**3
            peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3
            print(f"  [{label}] step {idx+1:02d}/{args.steps} (t={float(t.item()):6.1f}) | {dt:.2f}s | "
                  f"VRAM={cur_vram:.2f} GiB (peak={peak_vram:.2f} GiB)", flush=True)
        return step_times

    step_times_all = []
    if args.dual_resident:
        print("[3/4] Loading BOTH 14B Experts SIMULTANEOUSLY into 12GB VRAM (ZERO SWAPPING!)...", flush=True)
        t_ld = time.perf_counter()
        t_high, info_h = load_warpbit_dit_into_module(
            WanTransformer3DModel, args.high_ckpt, device=device, raw_dtype=dtype, config_dir=wan22_cfg / "transformer"
        )
        t_low, info_l = load_warpbit_dit_into_module(
            WanTransformer3DModel, args.low_ckpt, device=device, raw_dtype=dtype, config_dir=wan22_cfg / "transformer_2"
        )
        both_vram = torch.cuda.memory_allocated(device) / 1024**3
        print(f"      BOTH 14B Experts (28.58B params!) loaded in {time.perf_counter()-t_ld:.1f}s -> "
              f"Total Resident VRAM = {both_vram:.2f} GiB!", flush=True)
        step_times_all += run_expert_steps(t_high, high_steps, args.guidance_scale, "High-14B")
        step_times_all += run_expert_steps(t_low, low_steps, args.guidance_scale_2, "Low-14B")
        del t_high, t_low
        clear_dit_scratch()
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[3/4] Stage 1: Loading High-Noise 14B Expert 100% resident in VRAM (ZERO per-block offload)...", flush=True)
        t_ld = time.perf_counter()
        t_high, info_h = load_warpbit_dit_into_module(
            WanTransformer3DModel, args.high_ckpt, device=device, raw_dtype=dtype, config_dir=wan22_cfg / "transformer"
        )
        print(f"      High-Noise 14B loaded in {time.perf_counter()-t_ld:.1f}s -> VRAM = {info_h['allocated_gib']:.2f} GiB", flush=True)
        if args.warm_cache_mb > 0:
            wc = enable_dit_warm_cache(t_high, budget_mb=args.warm_cache_mb)
            print(f"      [WarmCache High-14B] {wc}", flush=True)
        step_times_all += run_expert_steps(t_high, high_steps, args.guidance_scale, "High-14B")
        clear_dit_warm_cache(t_high)
        del t_high
        clear_dit_scratch()
        gc.collect()
        torch.cuda.empty_cache()

        print("[3/4] Stage 2: Swapping once -> Low-Noise 14B Expert 100% resident in VRAM...", flush=True)
        t_ld = time.perf_counter()
        t_low, info_l = load_warpbit_dit_into_module(
            WanTransformer3DModel, args.low_ckpt, device=device, raw_dtype=dtype, config_dir=wan22_cfg / "transformer_2"
        )
        print(f"      Low-Noise 14B loaded in {time.perf_counter()-t_ld:.1f}s -> VRAM = {info_l['allocated_gib']:.2f} GiB", flush=True)
        if args.warm_cache_mb > 0:
            wc = enable_dit_warm_cache(t_low, budget_mb=args.warm_cache_mb)
            print(f"      [WarmCache Low-14B] {wc}", flush=True)
        step_times_all += run_expert_steps(t_low, low_steps, args.guidance_scale_2, "Low-14B")
        clear_dit_warm_cache(t_low)
        del t_low
        clear_dit_scratch()
        gc.collect()
        torch.cuda.empty_cache()

    denoise_sec = time.perf_counter() - t_denoise_start
    peak_dit_vram = torch.cuda.max_memory_allocated(device) / 1024**3

    del pos_emb, neg_emb
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Decoding 3D latents with Wan AutoencoderKLWan VAE...", flush=True)
    t_vae = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(str(shared_dir / "vae"), torch_dtype=torch.float32).to(device)
    vae.enable_tiling()
    latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    latents_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, 16, 1, 1, 1)
    lat_dec = latents.float() / latents_std + latents_mean
    video = vae.decode(lat_dec, return_dict=False)[0]  # [1, 3, T, H, W] in [-1, 1]
    video = ((video[0].clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, 3]
    vae_sec = time.perf_counter() - t_vae

    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video, str(out_mp4), fps=16)

    telemetry = {
        "model": "Wan2.2-T2V-A14B (27B MoE Dual-14B)",
        "gpu": torch.cuda.get_device_name(0),
        "mode": info_h["mode"],
        "dual_resident_27b_in_12gb": bool(args.dual_resident),
        "resolution": f"{args.width}x{args.height}",
        "num_frames": args.num_frames,
        "steps": args.steps,
        "seed": args.seed,
        "high_expert_vram_gib": info_h["allocated_gib"],
        "low_expert_vram_gib": info_l["allocated_gib"],
        "peak_dit_vram_gib": round(peak_dit_vram, 3),
        "avg_step_sec": round(sum(step_times_all) / max(1, len(step_times_all)), 2),
        "total_denoise_sec": round(denoise_sec, 2),
        "vae_decode_sec": round(vae_sec, 2),
        "out_mp4": str(out_mp4),
    }
    Path(args.out_json).write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("\n=== WAN2.2-A14B 12GB RTX 3060 COMPLETE ===", flush=True)
    print(json.dumps(telemetry, indent=2), flush=True)


if __name__ == "__main__":
    main()
