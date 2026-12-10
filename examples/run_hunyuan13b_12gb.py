"""Run HunyuanVideo-13B (Tencent Flagship MMDiT) on a single 12GB RTX 3060 (or 8GB GPU!) via WarpBit-DiT!

Compresses the 25.64 GiB BF16 13B MMDiT Transformer down to:
  - WarpBit-H4  (4.125-bit): 6.66 GiB VRAM (12GB GPU resident, zero per-block CPU offload!)
  - WarpBit-T2.5 (2.625-bit): ~4.4 GiB VRAM (fits even 6GB/8GB laptop GPUs!)
Uses O(1)-RAM layer-by-layer GPU streaming for LLaVA-Llama3-8B text encoding (<1 GiB CPU RAM!).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLHunyuanVideo,
    FlowMatchEulerDiscreteScheduler,
    HunyuanVideoPipeline,
    HunyuanVideoTransformer3DModel,
)
from diffusers.utils import export_to_video
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    LlamaConfig,
    LlamaTokenizerFast,
)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

from warpbit.dit import clear_dit_scratch, enable_dit_warm_cache, load_warpbit_dit_into_module
from warpbit.dit.quantize import StreamingSafetensorsReader

HY_PROMPT_TEMPLATE = (
    "<|start_header_id|>system<|end_header_id|>\n\n"
    "Describe the video by detailing the following aspects: "
    "1. The main content and theme of the video."
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects."
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects."
    "4. background environment, light, style and atmosphere."
    "5. camera angles, movements, and transitions used in the video:"
    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
)
HY_CROP_START = 95


@torch.inference_mode()
def encode_llama3_layer_streaming(
    llama_safetensors: Path,
    llama_cfg: LlamaConfig,
    tokenizer: LlamaTokenizerFast,
    prompt: str,
    device: torch.device,
    max_sequence_length: int = 256,
    num_hidden_layers_to_skip: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream LLaVA-Llama3-8B one transformer layer at a time onto GPU (<1 GiB CPU RAM, 100% lossless FP16!)."""
    formatted = HY_PROMPT_TEMPLATE.format(prompt)
    text_inputs = tokenizer(
        [formatted],
        max_length=max_sequence_length + HY_CROP_START,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
        return_length=False,
        return_overflowing_tokens=False,
        return_attention_mask=True,
    )
    input_ids = text_inputs.input_ids.to(device)
    attn_mask = text_inputs.attention_mask.to(device)
    seq_len = int(input_ids.shape[1])

    with StreamingSafetensorsReader(llama_safetensors) as r:
        keys = r.keys()
        # Detect optional prefix (e.g. "model." or "language_model.model.")
        prefix = ""
        for cand in ("language_model.model.", "model.", ""):
            if f"{cand}embed_tokens.weight" in keys:
                prefix = cand
                break

        emb_w = r.get_tensor(f"{prefix}embed_tokens.weight").to(device=device, dtype=torch.float16)
        hidden = torch.nn.functional.embedding(input_ids, emb_w)
        del emb_w

        # Build causal + padding 4D attention mask (1, 1, S, S) matching LlamaModel
        causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=torch.float16), diagonal=1)
        pad_mask = (1.0 - attn_mask[:, None, None, :].to(torch.float16)) * torch.finfo(torch.float16).min
        attn_4d = causal[None, None, :, :] + pad_mask

        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        rotary = LlamaRotaryEmbedding(config=llama_cfg).to(device)
        pos_emb = rotary(hidden, position_ids)

        # We need hidden_states[-(num_hidden_layers_to_skip + 1)] = output after layer (num_hidden_layers - skip - 1)
        target_layers = llama_cfg.num_hidden_layers - num_hidden_layers_to_skip
        for li in range(target_layers):
            layer_pref = f"{prefix}layers.{li}."
            layer_sd = {}
            for k in keys:
                if k.startswith(layer_pref):
                    layer_sd[k[len(layer_pref) :]] = r.get_tensor(k).to(device=device, dtype=torch.float16)
            layer = LlamaDecoderLayer(llama_cfg, layer_idx=li)
            layer.load_state_dict(layer_sd, strict=True, assign=True)
            layer = layer.to(device=device, dtype=torch.float16).eval()
            out = layer(
                hidden,
                attention_mask=attn_4d,
                position_ids=position_ids,
                position_embeddings=pos_emb,
            )
            hidden = out[0] if isinstance(out, tuple) else out
            del layer, layer_sd

    prompt_embeds = hidden[:, HY_CROP_START:].cpu()
    prompt_attn_mask = attn_mask[:, HY_CROP_START:].cpu()
    del hidden, attn_4d, rotary
    torch.cuda.empty_cache()
    return prompt_embeds, prompt_attn_mask


@torch.inference_mode()
def encode_clip_l(
    clip_safetensors: Path,
    clip_cfg: CLIPTextConfig,
    tokenizer_2: CLIPTokenizer,
    prompt: str,
    device: torch.device,
) -> torch.Tensor:
    clip = CLIPTextModel(clip_cfg)
    raw = {}
    with StreamingSafetensorsReader(clip_safetensors) as r:
        for k in r.keys():
            raw[k] = r.get_tensor(k)
    expected = set(clip.state_dict().keys())
    if raw and next(iter(raw)) not in expected:
        if any(k.startswith("text_model.") for k in raw):
            raw = {k.replace("text_model.", "", 1): v for k, v in raw.items()}
        else:
            raw = {f"text_model.{k}": v for k, v in raw.items()}
    clip.load_state_dict(raw, strict=False, assign=True)
    clip = clip.to(device=device, dtype=torch.float16).eval()
    toks = tokenizer_2(
        [prompt],
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    pooled = clip(toks.input_ids.to(device), output_hidden_states=False).pooler_output.cpu()
    del clip, raw
    torch.cuda.empty_cache()
    return pooled


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="HunyuanVideo-13B 12GB/8GB GPU Runner via WarpBit-DiT")
    ap.add_argument("--dit-ckpt", required=True, help="WarpBit quantized HunyuanVideo-13B transformer dir")
    ap.add_argument("--cfg-dir", default="/mnt/d/models_dit/HunyuanVideo-13B-Diffusers-Configs")
    ap.add_argument("--llama-file", default="/mnt/d/models_dit/HunyuanVideo-13B-BF16/split_files/text_encoders/llava_llama3_fp16.safetensors")
    ap.add_argument("--clip-file", default="/mnt/d/models_dit/HunyuanVideo-13B-BF16/split_files/text_encoders/clip_l.safetensors")
    ap.add_argument("--prompt", default="A cinematic shot of an astronaut riding a chestnut horse across a misty golden desert at sunset, dramatic dust trails catching warm volumetric sunlight, 35mm cinema lens, photorealistic, ultra detailed")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance-scale", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warm-cache-mb", type=float, default=0.0, help="Optional VRAM budget (MB) to warm-cache decoded DiT weights across denoising steps")
    ap.add_argument("--out-mp4", default="/mnt/d/models_dit/hunyuan13b_warpbit.mp4")
    ap.add_argument("--out-json", default="/mnt/d/models_dit/hunyuan13b_warpbit.json")
    ap.add_argument("--embed-cache", default="/mnt/d/models_dit/cache_hy13b_embeds.pt")
    args = ap.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    cfg_dir = Path(args.cfg_dir)
    cache_path = Path(args.embed_cache) if args.embed_cache else None
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(cfg_dir / "scheduler"))

    # 1. Encode prompt with O(1)-RAM layer-streaming LLaVA-Llama3-8B + CLIP-L (or load cache!)
    t0 = time.perf_counter()
    if cache_path and cache_path.exists():
        print(f"[1/4] Loading cached HunyuanVideo prompt embeddings from {cache_path}...", flush=True)
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        prompt_embeds = cached["prompt_embeds"]
        pooled_prompt_embeds = cached["pooled_prompt_embeds"]
        prompt_attention_mask = cached["prompt_attention_mask"]
    else:
        print("[1/4] Layer-streaming LLaVA-Llama3-8B + CLIP-L on GPU (<1 GiB CPU RAM)...", flush=True)
        tokenizer = LlamaTokenizerFast.from_pretrained(str(cfg_dir / "tokenizer"))
        tokenizer_2 = CLIPTokenizer.from_pretrained(str(cfg_dir / "tokenizer_2"))
        llama_cfg = LlamaConfig.from_json_file(str(cfg_dir / "text_encoder" / "config.json"))
        llama_cfg._attn_implementation = "eager"
        clip_cfg = CLIPTextConfig.from_json_file(str(cfg_dir / "text_encoder_2" / "config.json"))

        prompt_embeds, prompt_attention_mask = encode_llama3_layer_streaming(
            Path(args.llama_file), llama_cfg, tokenizer, args.prompt, device=device
        )
        pooled_prompt_embeds = encode_clip_l(
            Path(args.clip_file), clip_cfg, tokenizer_2, args.prompt, device=device
        )
        if cache_path:
            torch.save(
                {
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "prompt_attention_mask": prompt_attention_mask,
                },
                str(cache_path),
            )
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"      Prompt embeds ready {tuple(prompt_embeds.shape)} + pooled {tuple(pooled_prompt_embeds.shape)} "
        f"in {time.perf_counter()-t0:.1f}s (GPU freed!)",
        flush=True,
    )

    # 2. Load WarpBit quantized HunyuanVideo-13B MMDiT directly onto GPU!
    print("[2/4] Loading WarpBit quantized HunyuanVideo-13B MMDiT onto GPU...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    t_ld = time.perf_counter()
    transformer, info = load_warpbit_dit_into_module(
        HunyuanVideoTransformer3DModel,
        args.dit_ckpt,
        device=device,
        raw_dtype=dtype,
        config_dir=cfg_dir / "transformer",
    )
    print(
        f"      HunyuanVideo-13B loaded in {time.perf_counter()-t_ld:.1f}s -> VRAM = {info['allocated_gib']:.2f} GiB ({info['mode'].upper()})",
        flush=True,
    )
    if args.warm_cache_mb > 0:
        wc = enable_dit_warm_cache(transformer, budget_mb=args.warm_cache_mb)
        print(f"      [WarmCache] {wc}", flush=True)

    # 3. Denoise latents on GPU (zero CPU block offload!)
    vae = AutoencoderKLHunyuanVideo.from_pretrained(str(cfg_dir / "vae"), torch_dtype=torch.bfloat16)
    vae.enable_tiling()

    pipe = HunyuanVideoPipeline(
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        transformer=transformer,
        scheduler=scheduler,
    )

    t_gen = time.perf_counter()
    print(f"[3/4] Denoising {args.width}x{args.height}x{args.num_frames}f ({args.steps} steps, guidance={args.guidance_scale})...", flush=True)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    out_lat = pipe(
        prompt_embeds=prompt_embeds.to(device=device, dtype=dtype),
        pooled_prompt_embeds=pooled_prompt_embeds.to(device=device, dtype=dtype),
        prompt_attention_mask=prompt_attention_mask.to(device=device),
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=gen,
        output_type="latent",
        return_dict=True,
    )
    denoise_sec = time.perf_counter() - t_gen
    peak_dit_vram = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"      Denoising DONE in {denoise_sec:.1f}s ({denoise_sec/args.steps:.2f}s/step) | Peak DiT VRAM = {peak_dit_vram:.2f} GiB!", flush=True)

    # 4. Free 13B transformer and decode via 3D VAE on GPU
    latents = out_lat.frames
    del pipe, transformer, prompt_embeds, pooled_prompt_embeds, prompt_attention_mask
    clear_dit_scratch()
    gc.collect()
    torch.cuda.empty_cache()

    print("[4/4] Decoding 3D VAE latents to 24fps MP4...", flush=True)
    t_vae = time.perf_counter()
    vae = vae.to(device)
    latents = (latents / vae.config.scaling_factor).to(device=device, dtype=vae.dtype)
    video_t = vae.decode(latents, return_dict=False)[0]
    video_np = ((video_t[0].float().clamp(-1, 1) + 1.0) / 2.0).permute(1, 2, 3, 0).cpu().numpy()
    vae_sec = time.perf_counter() - t_vae

    out_mp4 = Path(args.out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video_np, str(out_mp4), fps=24)

    telemetry = {
        "model": "HunyuanVideo-13B (Tencent MMDiT)",
        "gpu": torch.cuda.get_device_name(0),
        "mode": info["mode"],
        "resolution": f"{args.width}x{args.height}",
        "num_frames": args.num_frames,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "dit_weights_vram_gib": info["allocated_gib"],
        "peak_dit_vram_gib": round(peak_dit_vram, 3),
        "total_denoise_sec": round(denoise_sec, 2),
        "sec_per_step": round(denoise_sec / args.steps, 2),
        "vae_decode_sec": round(vae_sec, 2),
        "out_mp4": str(out_mp4),
    }
    Path(args.out_json).write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_mp4} | Telemetry: {json.dumps(telemetry, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
