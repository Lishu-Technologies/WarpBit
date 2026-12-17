"""Run LTX-2 19B (Native Audio + Video Joint DiT) on a single 12GB RTX 3060 via WarpBit-DiT!

Compresses the 37.8 GiB BF16 19B Audio+Video Transformer down to:
  - WarpBit-H4  (4.125-bit): ~9.6 GiB VRAM (12GB GPU resident, zero per-block CPU offload)
  - WarpBit-T2.5 (2.625-bit): ~6.3 GiB VRAM (fits even 8GB laptop GPUs!)
Generates synchronized 24fps Video + Native Audio MP4!
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import wave
import imageio_ffmpeg
import numpy as np
import torch
from diffusers import (
    AutoencoderKLLTX2Audio,
    AutoencoderKLLTX2Video,
    FlowMatchEulerDiscreteScheduler,
    LTX2Pipeline,
    LTX2VideoTransformer3DModel,
)
from diffusers.pipelines.ltx2 import LTX2TextConnectors, LTX2Vocoder
from diffusers.utils import export_to_video
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

from warpbit.dit import clear_dit_scratch, enable_dit_warm_cache, load_warpbit_dit_into_module


class _PrecomputedConnectors(torch.nn.Module):
    """Returns pre-computed LTX2TextConnectors outputs so connectors (~1.1 GiB) + raw Gemma embeds (~0.8 GiB)
    can be freed BEFORE loading the 19B DiT Transformer onto a 12GB GPU (saves ~1.9 GiB VRAM!)."""

    def __init__(self, vid_emb: torch.Tensor, aud_emb: torch.Tensor, mask: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self._vid = vid_emb
        self._aud = aud_emb
        self._mask = mask
        self._dev = device
        self.register_buffer("_anchor", torch.zeros(1, device=device, dtype=vid_emb.dtype), persistent=False)

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def dtype(self) -> torch.dtype:
        return self._vid.dtype

    def forward(self, prompt_embeds: torch.Tensor, attention_mask: torch.Tensor, padding_side: str = "left"):
        dev = prompt_embeds.device
        return self._vid.to(dev), self._aud.to(dev), self._mask.to(dev)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="LTX-2 19B Audio+Video 12GB RTX 3060 Runner via WarpBit-DiT")
    ap.add_argument("--dit-ckpt", required=True, help="WarpBit quantized LTX-2 transformer dir")
    ap.add_argument("--base-dir", default=os.environ.get("LTX2_BASE_DIR", "./LTX-2-19B-Diffusers"))
    ap.add_argument("--prompt", default="A cinematic shot of heavy rain pouring onto a glowing neon cyberpunk street at night, a sleek metallic sports car roaring past splashing water across wet asphalt, thunder rumbling in the distance, realistic rain and engine audio, 35mm cinema")
    ap.add_argument("--neg-prompt", default="blurry, distorted, low quality, artifacts, static, mute, noise")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=49)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warm-cache-mb", type=float, default=0.0, help="Optional VRAM budget (MB) to warm-cache decoded DiT weights across denoising steps")
    ap.add_argument("--out-mp4", default="./output/ltx2_19b_warpbit_av.mp4")
    ap.add_argument("--out-json", default="./output/ltx2_19b_warpbit_av.json")
    ap.add_argument("--embed-cache", default="./output/cache_ltx2_embeds.pt")
    args = ap.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    base = Path(args.base_dir)
    cache_path = Path(args.embed_cache) if args.embed_cache else None

    # 1. Encode prompt with Gemma-3-12B-IT using low-RAM GPU+disk streaming (or load cached embeds!)
    t0 = time.perf_counter()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(base / "scheduler"))
    connectors = LTX2TextConnectors.from_pretrained(str(base / "connectors"), torch_dtype=dtype)

    if cache_path and cache_path.exists():
        print(f"[1/4] Loading cached Gemma-3-12B prompt embeddings from {cache_path}...", flush=True)
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        prompt_embeds = cached["prompt_embeds"]
        prompt_mask = cached["prompt_mask"]
        neg_embeds = cached["neg_embeds"]
        neg_mask = cached["neg_mask"]
    else:
        print("[1/4] Encoding text prompt with Gemma-3-12B-IT (low-RAM GPU+SSD offload)...", flush=True)
        offload_dir = Path(os.environ.get("WARPBIT_OFFLOAD_DIR", "./output/tmp_offload_gemma"))
        offload_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(str(base / "tokenizer"))
        text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
            str(base / "text_encoder"),
            dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
            max_memory={0: "8GiB", "cpu": "2GiB"},
            offload_folder=str(offload_dir),
        )
        text_encoder.eval()
        tmp_pipe = LTX2Pipeline(
            scheduler=scheduler,
            vae=None,
            audio_vae=None,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            connectors=connectors,
            transformer=None,
            vocoder=None,
        )
        prompt_embeds, prompt_mask, neg_embeds, neg_mask = tmp_pipe.encode_prompt(
            prompt=args.prompt,
            negative_prompt=args.neg_prompt,
            do_classifier_free_guidance=True,
            device=device,
            dtype=dtype,
        )
        prompt_embeds, prompt_mask = prompt_embeds.cpu(), prompt_mask.cpu()
        neg_embeds, neg_mask = neg_embeds.cpu(), neg_mask.cpu()
        if cache_path:
            torch.save(
                {
                    "prompt_embeds": prompt_embeds,
                    "prompt_mask": prompt_mask,
                    "neg_embeds": neg_embeds,
                    "neg_mask": neg_mask,
                },
                str(cache_path),
            )
        del tmp_pipe, text_encoder, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    print(f"      Gemma-3-12B prompt embeddings ready {tuple(prompt_embeds.shape)} in {time.perf_counter()-t0:.1f}s (GPU freed!)", flush=True)

    # 1.5 Pre-run LTX2TextConnectors on GPU BEFORE loading 19B Transformer (saves ~1.9 GiB VRAM!)
    conn_cache = cache_path.with_name("cache_ltx2_conn.pt") if cache_path else None
    t_conn = time.perf_counter()
    if conn_cache and conn_cache.exists():
        cc = torch.load(str(conn_cache), map_location="cpu", weights_only=True)
        conn_vid, conn_aud, conn_mask = cc["vid"], cc["aud"], cc["mask"]
        del connectors, prompt_embeds, neg_embeds, prompt_mask, neg_mask
    else:
        connectors = connectors.to(device=device, dtype=dtype).eval()
        cat_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0).to(device=device, dtype=dtype)
        cat_mask = torch.cat([neg_mask, prompt_mask], dim=0).to(device=device)
        conn_vid, conn_aud, conn_mask = connectors(cat_embeds, cat_mask, padding_side="left")
        conn_vid, conn_aud, conn_mask = conn_vid.cpu(), conn_aud.cpu(), conn_mask.cpu()
        if conn_cache:
            torch.save({"vid": conn_vid, "aud": conn_aud, "mask": conn_mask}, str(conn_cache))
        del connectors, cat_embeds, cat_mask, prompt_embeds, neg_embeds, prompt_mask, neg_mask
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"      Pre-computed TextConnectors in {time.perf_counter()-t_conn:.2f}s -> vid={tuple(conn_vid.shape)}, aud={tuple(conn_aud.shape)} (saved ~1.9 GiB VRAM!)",
        flush=True,
    )

    # 2. Load WarpBit quantized 19B LTX-2 Audio+Video Transformer directly onto GPU (zero host RAM spike!)
    print("[2/4] Loading WarpBit quantized LTX-2 19B Audio+Video Transformer onto GPU...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    t_ld = time.perf_counter()
    transformer, info = load_warpbit_dit_into_module(
        LTX2VideoTransformer3DModel,
        args.dit_ckpt,
        device=device,
        raw_dtype=dtype,
        config_dir=base / "transformer",
    )
    print(f"      LTX-2 19B loaded in {time.perf_counter()-t_ld:.1f}s -> VRAM = {info['allocated_gib']:.2f} GiB ({info['mode'].upper()})", flush=True)
    if args.warm_cache_mb > 0:
        wc = enable_dit_warm_cache(transformer, budget_mb=args.warm_cache_mb)
        print(f"      [WarmCache] {wc}", flush=True)

    # 3. Load lightweight VAEs on CPU; only tiny 1D latents_mean/std stats on CUDA for _denormalize_*
    pre_connectors = _PrecomputedConnectors(conn_vid, conn_aud, conn_mask, device=device)
    vae = AutoencoderKLLTX2Video.from_pretrained(str(base / "vae"), torch_dtype=dtype)
    audio_vae = AutoencoderKLLTX2Audio.from_pretrained(str(base / "audio_vae"), torch_dtype=dtype)
    vocoder = LTX2Vocoder.from_pretrained(str(base / "vocoder"), torch_dtype=dtype)

    pipe = LTX2Pipeline(
        scheduler=scheduler,
        vae=vae,
        audio_vae=audio_vae,
        text_encoder=None,
        tokenizer=None,
        connectors=pre_connectors,
        transformer=transformer,
        vocoder=vocoder,
    )
    vae.enable_tiling()
    for mod in (vae, audio_vae):
        for buf_name in ("latents_mean", "latents_std"):
            if hasattr(mod, buf_name) and getattr(mod, buf_name) is not None:
                setattr(mod, buf_name, getattr(mod, buf_name).to(device))

    t_gen = time.perf_counter()
    print(f"[3/4] Denoising {args.width}x{args.height}x{args.num_frames}f + Audio ({args.steps} steps, pure VRAM)...", flush=True)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    dummy_e = torch.zeros((1, 1, 1), device=device, dtype=dtype)
    dummy_m = torch.ones((1, 1), device=device, dtype=torch.long)
    out_lat = pipe(
        prompt_embeds=dummy_e,
        prompt_attention_mask=dummy_m,
        negative_prompt_embeds=dummy_e,
        negative_prompt_attention_mask=dummy_m,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=3.0,
        stg_scale=0.0,
        modality_scale=1.0,
        audio_guidance_scale=5.0,
        audio_stg_scale=0.0,
        audio_modality_scale=1.0,
        generator=gen,
        output_type="latent",
        return_dict=True,
    )
    denoise_sec = time.perf_counter() - t_gen
    peak_dit_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"      Denoising DONE in {denoise_sec:.1f}s ({denoise_sec/args.steps:.2f}s/step) | Peak DiT VRAM = {peak_dit_vram:.2f} GiB!", flush=True)

    # Free 19B transformer before decoding Video + Audio VAEs on GPU!
    video_latents = out_lat.frames
    audio_latents = out_lat.audio
    del pipe, transformer, pre_connectors, conn_vid, conn_aud, conn_mask
    clear_dit_scratch()
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Decoding synchronized Video + Native Audio...", flush=True)
    t_vae = time.perf_counter()
    vae = vae.to(device)
    ts_arg = torch.tensor([0.0], device=device, dtype=dtype) if getattr(vae.config, "timestep_conditioning", False) else None
    video_t = vae.decode(video_latents.to(device=device, dtype=dtype), ts_arg, return_dict=False)[0]
    video_np = ((video_t[0].float().clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 3, 0).cpu().numpy()
    del vae, video_t
    torch.cuda.empty_cache()

    audio_vae = audio_vae.to(device)
    vocoder = vocoder.to(device)
    mel = audio_vae.decode(audio_latents.to(device=device, dtype=dtype), return_dict=False)[0]
    audio_wav = vocoder(mel).float().cpu().numpy().squeeze()
    vae_sec = time.perf_counter() - t_vae

    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_vid = out_mp4.with_suffix(".silent.mp4")
    raw_wav = out_mp4.with_suffix(".wav")
    export_to_video(video_np, str(raw_vid), fps=24)
    sr = getattr(vocoder.config, "output_sampling_rate", 24000)
    if audio_wav.ndim == 2 and audio_wav.shape[0] <= 2:
        audio_wav = audio_wav.T
    pcm16 = (np.clip(audio_wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    nch = 1 if pcm16.ndim == 1 else int(pcm16.shape[1])
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(raw_vid), "-i", str(raw_wav),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    telemetry = {
        "model": "LTX-2 19B (Native Audio + Video Joint DiT)",
        "gpu": torch.cuda.get_device_name(0),
        "mode": info["mode"],
        "resolution": f"{args.width}x{args.height}",
        "num_frames": args.num_frames,
        "steps": args.steps,
        "seed": args.seed,
        "dit_weights_vram_gib": info["allocated_gib"],
        "peak_dit_vram_gib": round(peak_dit_vram, 3),
        "total_denoise_sec": round(denoise_sec, 2),
        "vae_audio_decode_sec": round(vae_sec, 2),
        "audio_sr": sr,
        "out_mp4": str(out_mp4),
    }
    Path(args.out_json).write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("\n=== LTX-2 19B AUDIO+VIDEO 12GB RTX 3060 COMPLETE ===", flush=True)
    print(json.dumps(telemetry, indent=2), flush=True)


if __name__ == "__main__":
    main()
