"""Drop-in Zero-Offload Inference Engine for Qwen3-Omni-30B-A3B-WarpBit-T1.5 on Single 12 GB GPU!
Loads the ~8.7 GiB WarpBit checkpoint directly into official `Qwen3OmniMoeForConditionalGeneration`:
  - Thinker 48L x 128 Experts -> Fused 0-LUT T1.5-1024S CUDA kernel (0.317 ms/layer!)
  - Talker  20L x 128 Experts -> Fused 0-LUT T2.0-1024S CUDA kernel (0.110 ms/layer!)
  - Attn / Embed / LM_Head / AudioTower / Visual -> Bank-free H4-G128 CUDA kernel
  - Code2Wav Vocoder + CodePredictor + Routers + Norms -> 100% Lossless Native BF16!
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import wave
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.cpp_extension import load
from transformers import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeProcessor,
)

CUDA_SRC = str(Path(__file__).resolve().parent.parent / "csrc" / "qwen3_omni_kernels.cu")


def get_omni_ext():
    return load(
        name="warpbit_qwen3_omni_cuda_v1",
        sources=[CUDA_SRC],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


class WarpBitH4Linear(nn.Module):
    """Drop-in replacement for nn.Linear using WarpBit H4-G128 (bank-free GEMV M<=6, fast dequant M>6)."""

    def __init__(self, ext, packed_q: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.ext = ext
        self.register_buffer("h4_p", packed_q, persistent=False)
        self.register_buffer("h4_s", scales, persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=False)
        else:
            self.bias = None
        self.out_features = int(packed_q.size(0))
        self.in_features = int(scales.size(1)) * 128

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        orig_dtype = x2d.dtype
        if orig_dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        x_had = self.ext.fwht128_bf16(x2d)
        M = int(x_had.size(0))
        if M <= 6:
            y = self.ext.gemv_h4_g128_bf16(x_had, self.h4_p, self.h4_s)
        else:
            w_bf16 = self.ext.dequant_h4_g128_bf16(self.h4_p, self.h4_s)
            y = F.linear(x_had, w_bf16)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        y = y.view(*orig_shape[:-1], self.out_features)
        return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)


class WarpBitH4Embedding(nn.Module):
    """Drop-in replacement for nn.Embedding using on-the-fly H4-G128 row unpack."""

    def __init__(self, ext, packed_q: torch.Tensor, scales: torch.Tensor):
        super().__init__()
        self.ext = ext
        self.register_buffer("h4_p", packed_q, persistent=False)
        self.register_buffer("h4_s", scales, persistent=False)
        self.num_embeddings = int(packed_q.size(0))
        self.embedding_dim = int(scales.size(1)) * 128

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_had = self.ext.embed_h4_g128_bf16(input_ids, self.h4_p, self.h4_s)
        return self.ext.fwht128_bf16(emb_had)


class WarpBit1024sExperts(nn.Module):
    """Drop-in replacement for Qwen3OmniMoe{Thinker,Talker}TextExperts using fused 0-LUT 1024-state CUDA."""

    def __init__(self, ext, gu_p, gu_s0, gu_s, dn_p, dn_s0, dn_s, bits: int):
        super().__init__()
        self.ext = ext
        self.bits = bits
        self.register_buffer("gu_p", gu_p, persistent=False)
        self.register_buffer("gu_s0", gu_s0, persistent=False)
        self.register_buffer("gu_s", gu_s, persistent=False)
        self.register_buffer("dn_p", dn_p, persistent=False)
        self.register_buffer("dn_s0", dn_s0, persistent=False)
        self.register_buffer("dn_s", dn_s, persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        x = hidden_states.to(torch.bfloat16).contiguous()
        ids = top_k_index.to(torch.int64).contiguous()
        w = top_k_weights.to(torch.bfloat16).contiguous()
        out = self.ext.moe_forward_1024s_0lut(
            x, ids, w,
            self.gu_p, self.gu_s0, self.gu_s,
            self.dn_p, self.dn_s0, self.dn_s,
            self.bits,
        )
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def map_ckpt_key_to_model(k: str) -> str:
    """Map Qwen3-Omni-30B-A3B checkpoint key names to transformers 5.22.2 Qwen3OmniMoeForConditionalGeneration paths."""
    if k.startswith("thinker.audio_tower."):
        return "thinker.model." + k[len("thinker."):]
    if k.startswith("thinker.visual."):
        return "thinker.model." + k[len("thinker."):]
    if k.startswith("thinker.model.layers.") or k.startswith("thinker.model.embed_tokens.") or k.startswith("thinker.model.norm."):
        return "thinker.model.language_model." + k[len("thinker.model."):]
    return k


def set_module_by_path(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = new_mod
    else:
        setattr(cur, last, new_mod)


def get_module_by_path(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


def load_warpbit_qwen3_omni(ckpt_dir: str, device: str = "cuda", enable_audio_output: bool = True):
    t0 = time.perf_counter()
    ckpt = Path(ckpt_dir)
    ext = get_omni_ext()

    cfg = Qwen3OmniMoeConfig.from_json_file(str(ckpt / "config.json"))
    with torch.device("meta"):
        model = Qwen3OmniMoeForConditionalGeneration(cfg)

    index = json.load(open(ckpt / "warpbit_omni_index.json"))
    wmap = index["weight_map"]

    # Group tensors by shard so we read each output shard ONCE!
    by_shard = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)

    # Collect biases that belong to H4 linears, and pending MoE pieces
    h4_pairs = {}      # base_mod_path -> {"p": ..., "s": ...}
    h4_biases = {}     # base_mod_path -> bias tensor
    moe_packs = {}     # experts_mod_path -> dict
    bf16_params = {}   # mapped_param_name -> tensor

    for sh, keys in sorted(by_shard.items()):
        with safe_open(str(ckpt / sh), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                mk = map_ckpt_key_to_model(k)
                if mk.endswith(".weight.h4_p"):
                    mp = mk[:-len(".weight.h4_p")]
                    h4_pairs.setdefault(mp, {})["p"] = t.to(device, non_blocking=True)
                elif mk.endswith(".weight.h4_s"):
                    mp = mk[:-len(".weight.h4_s")]
                    h4_pairs.setdefault(mp, {})["s"] = t.to(device, non_blocking=True)
                elif ".mlp.experts." in mk and (mk.endswith(("_p", "_s0", "_s"))):
                    # e.g. ...mlp.experts.gate_up_proj.t15_p
                    idx_e = mk.index(".mlp.experts.") + len(".mlp.experts")
                    epath = mk[:idx_e]
                    sub = mk[idx_e + 1:]  # gate_up_proj.t15_p
                    moe_packs.setdefault(epath, {})[sub] = t.to(device, non_blocking=True)
                else:
                    bf16_params[mk] = t.to(device, non_blocking=True)

    # Extract biases belonging to H4 modules
    for mp in list(h4_pairs.keys()):
        bk = mp + ".bias"
        if bk in bf16_params:
            h4_biases[mp] = bf16_params.pop(bk)

    # 1. Replace all H4 Linear & Embedding modules
    for mp, d in h4_pairs.items():
        orig = get_module_by_path(model, mp)
        if isinstance(orig, nn.Embedding):
            set_module_by_path(model, mp, WarpBitH4Embedding(ext, d["p"], d["s"]))
        else:
            set_module_by_path(model, mp, WarpBitH4Linear(ext, d["p"], d["s"], h4_biases.get(mp)))

    # 2. Replace all 68 MoE Expert blocks (48 Thinker T1.5 + 20 Talker T2.0)
    for epath, d in moe_packs.items():
        if "gate_up_proj.t15_p" in d:
            mod = WarpBit1024sExperts(
                ext,
                d["gate_up_proj.t15_p"], d["gate_up_proj.t15_s0"], d["gate_up_proj.t15_s"],
                d["down_proj.t15_p"], d["down_proj.t15_s0"], d["down_proj.t15_s"],
                bits=3,
            )
        else:
            mod = WarpBit1024sExperts(
                ext,
                d["gate_up_proj.t20_p"], d["gate_up_proj.t20_s0"], d["gate_up_proj.t20_s"],
                d["down_proj.t20_p"], d["down_proj.t20_s0"], d["down_proj.t20_s"],
                bits=4,
            )
        set_module_by_path(model, epath, mod)

    # 3. Assign remaining lossless BF16 parameters & buffers directly onto target device
    assigned = 0
    for pname, tensor in bf16_params.items():
        parts = pname.split(".")
        parent = get_module_by_path(model, ".".join(parts[:-1]))
        attr = parts[-1]
        if attr in parent._parameters:
            parent._parameters[attr] = nn.Parameter(tensor, requires_grad=False)
            assigned += 1
        elif attr in parent._buffers:
            parent._buffers[attr] = tensor
            assigned += 1
        else:
            parent.register_buffer(attr, tensor, persistent=False)
            assigned += 1

    # 4. Properly re-initialize ALL 7 non-persistent buffer modules (RoPE, Sinusoids, Code2Wav code_offset!)
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeRotaryEmbedding,
        Qwen3OmniMoeTalkerRotaryEmbedding,
        Qwen3OmniMoeThinkerTextRotaryEmbedding,
        Qwen3OmniMoeVisionRotaryEmbedding,
        SinusoidsPositionEmbedding,
    )
    # 4a. AudioTower SinusoidsPositionEmbedding
    ap = model.thinker.model.audio_tower.positional_embedding
    model.thinker.model.audio_tower.positional_embedding = SinusoidsPositionEmbedding(
        ap.positional_embedding.shape[0], ap.positional_embedding.shape[1]
    ).to(device)
    # 4b. Vision Rotary
    model.thinker.model.visual.rotary_pos_emb = Qwen3OmniMoeVisionRotaryEmbedding(
        cfg.thinker_config.vision_config
    ).to(device)
    # 4c. Thinker / Talker / CodePredictor / Code2Wav Rotary Embeddings
    model.thinker.model.language_model.rotary_emb = Qwen3OmniMoeThinkerTextRotaryEmbedding(
        cfg.thinker_config.text_config
    ).to(device)
    model.talker.model.rotary_emb = Qwen3OmniMoeTalkerRotaryEmbedding(
        cfg.talker_config.text_config
    ).to(device)
    model.talker.code_predictor.model.rotary_emb = Qwen3OmniMoeRotaryEmbedding(
        cfg.talker_config.code_predictor_config
    ).to(device)
    model.code2wav.pre_transformer.rotary_emb = Qwen3OmniMoeRotaryEmbedding(
        cfg.code2wav_config
    ).to(device)
    # 4d. Code2Wav code_offset buffer (critical for multi-codebook vocoder!)
    c2w_cfg = cfg.code2wav_config
    model.code2wav.register_buffer(
        "code_offset",
        torch.arange(c2w_cfg.num_quantizers, device=device, dtype=torch.int64).view(1, -1, 1) * c2w_cfg.codebook_size,
        persistent=False,
    )

    # Sanity check: verify ZERO meta tensors remain anywhere!
    for name, mod in model.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                print(f"  [WARN] Unfilled meta buffer: {name}.{bname}", flush=True)
                mod._buffers[bname] = torch.zeros_like(buf, device=device)
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.is_meta:
                print(f"  [WARN] Unfilled meta param: {name}.{pname} {tuple(p.shape)}", flush=True)
                mod._parameters[pname] = nn.Parameter(torch.zeros_like(p, device=device), requires_grad=False)

    gc.collect()
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated() / 1024**3
    print(
        f"[WarpBit Qwen3-Omni-30B-A3B-T1.5 LOADED] {time.perf_counter()-t0:.2f}s | "
        f"H4={len(h4_pairs)} | MoE={len(moe_packs)} | BF16={assigned} | VRAM={vram_gb:.3f} GiB",
        flush=True,
    )
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--prompt", default="你好！请用简洁自然、富有感情的中文介绍一下什么是端到端全双工语音大模型。")
    ap.add_argument("--audio-in", default="")
    ap.add_argument("--wav-out", default="/tmp/qwen3_omni_warpbit_out.wav")
    ap.add_argument("--speaker", default="Chelsie")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    processor = Qwen3OmniMoeProcessor.from_pretrained(args.ckpt_dir)
    model = load_warpbit_qwen3_omni(args.ckpt_dir)

    content = []
    if args.audio_in:
        content.append({"type": "audio", "audio": args.audio_in})
    content.append({"type": "text", "text": args.prompt})
    conv = [
        {"role": "system", "content": [{"type": "text", "text": "You are Qwen, a helpful, concise, natural voice assistant."}]},
        {"role": "user", "content": content},
    ]

    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios = None
    if args.audio_in:
        with wave.open(args.audio_in, "rb") as wf:
            nch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if nch > 1:
                wav = wav.reshape(-1, nch).mean(axis=-1)
        audios = [wav]
    inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True).to("cuda")
    for k, v in list(inputs.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inputs[k] = v.to(torch.bfloat16)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        text_ids, audio = model.generate(
            **inputs,
            speaker=args.speaker,
            thinker_max_new_tokens=args.max_new_tokens,
            return_audio=True,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    in_len = inputs["input_ids"].shape[1]
    gen_ids = text_ids[:, in_len:]
    out_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    print(f"\n[TEXT OUT] ({gen_ids.shape[1]} toks in {dt:.2f}s | Peak VRAM={peak_gb:.3f} GiB):\n{out_text}", flush=True)
    if audio is not None:
        wav_np = np.clip(audio.reshape(-1).detach().cpu().float().numpy(), -1.0, 1.0)
        pcm16 = (wav_np * 32767.0).astype(np.int16)
        with wave.open(args.wav_out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(pcm16.tobytes())
        dur = len(wav_np) / 24000.0
        print(f"[AUDIO OUT] Saved {args.wav_out} ({dur:.2f}s @ 24kHz | Peak VRAM={peak_gb:.3f} GiB)", flush=True)


if __name__ == "__main__":
    main()
