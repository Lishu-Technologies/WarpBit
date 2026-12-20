"""WarpBit v0.8 Standalone Pure-FP16 CUDA-Graph + Online Flash-Decode GQA + Outlier Guard Engine.

Zero vLLM dependency. Loads any `warpbit_v6_256s_dualpipe` or `warpbit_v8_outlier_guard` Dense LLM
checkpoint (`Qwen2.5`, `Llama`, `Mistral`, etc.) directly from disk into GPU with:
  - Zero-Copy Pinned Host Q4 `embed_tokens` (0.00 GiB GPU VRAM)
  - 256S Dual-Pipeline (2.00b / 2.50b) + Optional H4-Chirp layers
  - WarpBit v0.8 Zero-Data Outlier Guard fused 1-launch residual (`libwarpbit_v08.so`)
  - Online Flash-Decode GQA (`launch_gqa_decode_b1_fp16`) + Fused RMSNorm/SwiGLU/RoPE
  - Full-Model CUDA Graph B=1 Decode (ZERO PyTorch ops inside the decode loop!)
  - Exact Prefill forward returning full logits for real WikiText-2 / NLL PPL evaluation
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from warpbit.kernels import get_f2_256s_lib, get_h4_lib, get_v08_lib, get_zc_lib
from warpbit.vault_v2 import VaultKeyV2


def _rmsnorm_fp16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.float16) * w


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class WarpBitV8Engine:
    """Reusable Pure-FP16 CUDA-Graph Engine supporting both v0.7 (256S) and v0.8 (256S + Outlier Guard)."""

    def __init__(
        self,
        model_dir: str | Path,
        device: torch.device | str = "cuda",
        max_cache_len: int = 2048,
        vault_key: VaultKeyV2 | None = None,
        passphrase: str | None = None,
        raw_key_32b: bytes | None = None,
    ):
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.max_cache_len = int(max_cache_len)
        self.ld = get_f2_256s_lib()
        self.lh4 = get_h4_lib()
        self.lzc = get_zc_lib()
        self.lv8 = get_v08_lib()

        # VaultKey v2 detection & unlock (supports public, vault_v2_aead, and vault_v2_ctf modes)
        manifest_p = self.model_dir / "vault_v2_manifest.json"
        self.vault_v2: VaultKeyV2 | None = vault_key
        if self.vault_v2 is None and manifest_p.exists():
            self.vault_v2 = VaultKeyV2.unlock_from_manifest(
                self.model_dir, passphrase=passphrase, raw_key_32b=raw_key_32b
            )
        self.use_aead_files = bool(self.vault_v2 is not None and self.vault_v2.mode == "vault_v2_aead")

        def _load_bundle(rel_stem: str) -> dict[str, torch.Tensor]:
            wbv2_p = self.model_dir / f"{rel_stem}.wbv2"
            st_p = self.model_dir / f"{rel_stem}.safetensors"
            if self.use_aead_files:
                assert self.vault_v2 is not None
                if not wbv2_p.exists():
                    from warpbit.vault_v2 import VaultTamperError
                    raise VaultTamperError(
                        f"AEAD downgrade rejected: expected encrypted bundle '{rel_stem}.wbv2' in vault_v2_aead mode."
                    )
                return self.vault_v2.load_encrypted_tensors(wbv2_p, file_tag=rel_stem)
            out: dict[str, torch.Tensor] = {}
            with safe_open(str(st_p), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out[k] = f.get_tensor(k)
            return out

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg.get("text_config", cfg)
        meta_p = self.model_dir / "warpbit_v6_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        self.use_randh128 = meta.get("rotation", "f2_chirp") in ("rand_sign_h128", "rand_sign_h128_keyed_v2")
        self.lm_head_randh128 = meta.get("lm_head_rotation", "f2_chirp") in ("rand_sign_h128", "rand_sign_h128_keyed_v2")
        self.use_keyed_randh128 = bool(self.vault_v2 is not None and self.use_randh128)
        self.hidden = int(tcfg["hidden_size"])
        self.n_layers = int(tcfg["num_hidden_layers"])
        self.n_q = int(tcfg["num_attention_heads"])
        self.n_kv = int(tcfg["num_key_value_heads"])
        self.hd = int(tcfg.get("head_dim", self.hidden // self.n_q))
        self.inter = int(tcfg["intermediate_size"])
        self.q_dim = self.n_q * self.hd
        self.kv_dim = self.n_kv * self.hd
        self.qkv_dim = self.q_dim + 2 * self.kv_dim
        self.eps = float(tcfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(tcfg.get("rope_theta", 1000000.0))
        self.attn_scale = 1.0 / math.sqrt(self.hd)

        vk_legacy_p = self.model_dir / "vault_key_384b.json"
        if self.vault_v2 is not None:
            k0, k1, k2, k3 = self.vault_v2.derive_codebook_keys_v2("global_256s_v1compat")
            self.ld.f2_256s_set_vault_keys(k0, k1, k2, k3)
        elif vk_legacy_p.exists():
            vk_raw = json.loads(vk_legacy_p.read_text(encoding="utf-8"))
            dA, dB, dH = int(vk_raw["digest"][0]), int(vk_raw["digest"][1]), int(vk_raw["digest"][2])
            c_phi = vk_raw["c_phi"]
            self.ld.f2_256s_set_vault_keys(
                (int(c_phi[dA & 63]) & 0xFFFFFFFF) | 1,
                int(c_phi[dB & 63]) & 0xFFFFFFFF,
                int(c_phi[dH & 63]) & 0xFFFFFFFF,
                int(c_phi[(dA ^ dB ^ dH) & 63]) & 0xFFFFFFFF,
            )

        # Precompute RoPE tables [max_cache_len, hd]
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.hd, 2, device=self.device, dtype=torch.float32) / self.hd))
        t_pos = torch.arange(self.max_cache_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().to(torch.float16).contiguous()
        self.sin_table = emb.sin().to(torch.float16).contiguous()

        # Zero-Copy Pinned Host Q4 embed_tokens (0.00 GiB GPU VRAM) + optional Cone-Decentering mu [hidden] (~7 KB)
        emb_d = _load_bundle("embed_tokens_q4")
        qr_c = emb_d["embed_tokens.h4_qr"].contiguous()
        s_c = emb_d["embed_tokens.h4_s"].contiguous()
        self.vocab_size = int(qr_c.size(0))
        self.emb_qr_dev = self.lzc.zc_alloc_and_copy_mapped(qr_c.data_ptr(), qr_c.nbytes)
        self.emb_s_dev = self.lzc.zc_alloc_and_copy_mapped(s_c.data_ptr(), s_c.nbytes)
        self.emb_cone_mu = (
            emb_d["embed_tokens.cone_mu"].to(device=self.device, dtype=torch.float16).contiguous()
            if "embed_tokens.cone_mu" in emb_d
            else None
        )
        del emb_d, qr_c, s_c

        # lm_head (H4) + final norm
        lm_d = _load_bundle("lm_head_h4")
        self.lm_qt = lm_d["lm_head.h4_qt"].to(self.device)
        self.lm_s = lm_d["lm_head.h4_s"].to(self.device)
        norm_k = next(k for k in lm_d.keys() if k.endswith(".norm.weight"))
        self.norm_w = lm_d[norm_k].to(device=self.device, dtype=torch.float16)
        self.lm_rot_masks = self.vault_v2.derive_randh128_masks("lm_head") if self.use_keyed_randh128 else None
        del lm_d

        # Load all decoder layers
        self.layers: list[dict] = []
        self.v08_proj_count = 0
        for i in range(self.n_layers):
            stem2 = f"layers/layer_{i:02d}"
            stem3 = f"layers/layer_{i:03d}"
            stem = stem2 if ((self.model_dir / f"{stem2}.wbv2").exists() or (self.model_dir / f"{stem2}.safetensors").exists()) else stem3
            f_d = _load_bundle(stem)
            keys = set(f_d.keys())
            lp = f"model.language_model.layers.{i}" if any(k.startswith("model.language_model.") for k in keys) else f"model.layers.{i}"
            is_h4 = f"{lp}.self_attn.qkv_proj.h4_qt" in keys

            qkv_bias = None
            if f"raw::{lp}.self_attn.q_proj.bias" in keys:
                qb = f_d[f"raw::{lp}.self_attn.q_proj.bias"].to(device=self.device, dtype=torch.float16)
                kb = f_d[f"raw::{lp}.self_attn.k_proj.bias"].to(device=self.device, dtype=torch.float16)
                vb = f_d[f"raw::{lp}.self_attn.v_proj.bias"].to(device=self.device, dtype=torch.float16)
                qkv_bias = torch.cat([qb, kb, vb], dim=0).contiguous()

            ldict: dict = {
                "is_h4": is_h4,
                "in_norm": f_d[f"raw::{lp}.input_layernorm.weight"].to(device=self.device, dtype=torch.float16),
                "post_norm": f_d[f"raw::{lp}.post_attention_layernorm.weight"].to(device=self.device, dtype=torch.float16),
                "qkv_bias": qkv_bias,
            }
            for tag, sub in (("qkv", "self_attn.qkv_proj"), ("o", "self_attn.o_proj"), ("gu", "mlp.gate_up_proj"), ("dn", "mlp.down_proj")):
                ldict[f"{tag}_rot_masks"] = (
                    self.vault_v2.derive_randh128_masks(f"layer_{i}.{sub}") if self.use_keyed_randh128 else None
                )
                if is_h4:
                    ldict[f"{tag}_qt"] = f_d[f"{lp}.{sub}.h4_qt"].to(self.device)
                    ldict[f"{tag}_s"] = f_d[f"{lp}.{sub}.h4_s"].to(self.device)
                else:
                    base = f"{lp}.{sub}"
                    ldict[f"{tag}_q4"] = f_d[f"{base}.dp_q4"].to(self.device)
                    is_sc16 = f"{base}.sc16_s" in keys
                    ldict[f"{tag}_sc16"] = is_sc16
                    ldict[f"{tag}_s"] = f_d[f"{base}.sc16_s" if is_sc16 else f"{base}.dp_s"].to(self.device)
                    ldict[f"{tag}_q1"] = f_d[f"{base}.dp_q1"].to(self.device) if f"{base}.dp_q1" in keys else None
                    if f"{base}.v08_wsal" in keys and f"{base}.v08_cidx" in keys:
                        ldict[f"{tag}_wsal"] = f_d[f"{base}.v08_wsal"].to(device=self.device, dtype=torch.float16).contiguous()
                        ldict[f"{tag}_cidx"] = f_d[f"{base}.v08_cidx"].to(device=self.device, dtype=torch.int32).contiguous()
                        self.v08_proj_count += 1
                    else:
                        ldict[f"{tag}_wsal"] = None
                        ldict[f"{tag}_cidx"] = None
            del f_d
            self.layers.append(ldict)

        # Static KV Cache
        self.k_cache = [torch.zeros((self.n_kv, self.max_cache_len, self.hd), device=self.device, dtype=torch.float16) for _ in range(self.n_layers)]
        self.v_cache = [torch.zeros((self.n_kv, self.max_cache_len, self.hd), device=self.device, dtype=torch.float16) for _ in range(self.n_layers)]

        # Scratch buffers
        max_rows = max(self.vocab_size, 2 * self.inter, self.qkv_dim)
        self.tmp_f32 = torch.empty((8 * max_rows,), device=self.device, dtype=torch.float32)
        self.prefill_buf = torch.empty((2048 * max(self.inter, self.hidden),), device=self.device, dtype=torch.float16)

        # Static B=1 buffers for Full-Model CUDA Graph
        self.static_tok = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.cur_pos = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.b_x = torch.empty((1, self.hidden), device=self.device, dtype=torch.float16)
        self.b_xn = torch.empty((1, self.hidden), device=self.device, dtype=torch.float16)
        self.b_xmask = torch.empty((1, max(self.hidden, self.inter, self.q_dim)), device=self.device, dtype=torch.float16)
        self.b_xrot = torch.empty((1, self.hidden), device=self.device, dtype=torch.float16)
        self.b_qkv = torch.empty((1, self.qkv_dim), device=self.device, dtype=torch.float16)
        self.b_qrot = torch.empty((1, self.q_dim), device=self.device, dtype=torch.float16)
        self.b_attn = torch.empty((1, self.q_dim), device=self.device, dtype=torch.float16)
        self.b_oproj = torch.empty((1, self.hidden), device=self.device, dtype=torch.float16)
        self.b_gu = torch.empty((1, 2 * self.inter), device=self.device, dtype=torch.float16)
        self.b_act = torch.empty((1, self.inter), device=self.device, dtype=torch.float16)
        self.b_actrot = torch.empty((1, self.inter), device=self.device, dtype=torch.float16)
        self.b_dn = torch.empty((1, self.hidden), device=self.device, dtype=torch.float16)
        self.static_logits = torch.empty((1, self.vocab_size), device=self.device, dtype=torch.float16)

        # Capture Full-Model CUDA Graph
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(3):
                self._decode_b1_graph_body()
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(self.graph):
                self._decode_b1_graph_body()
        torch.cuda.synchronize()

        self.load_s = round(time.perf_counter() - t0, 2)
        self.vram_gib = round(torch.cuda.memory_allocated(self.device) / 1024 ** 3, 3)

    def _embed_fp16(self, ids_p: int, out_p: int, n_tok: int, st: int):
        if self.emb_cone_mu is not None:
            self.lh4.launch_h4_embed_decentered_fp16(
                self.emb_qr_dev, self.emb_s_dev, self.emb_cone_mu.data_ptr(),
                ids_p, out_p, n_tok, self.hidden, self.vocab_size, st,
            )
        else:
            self.lh4.launch_h4_embed_fp16(
                self.emb_qr_dev, self.emb_s_dev, ids_p, out_p,
                n_tok, self.hidden, self.vocab_size, st,
            )

    def _rot_fp16(
        self,
        src_p: int,
        dst_p: int,
        m: int,
        k: int,
        st: int,
        use_randh: bool | None = None,
        rot_masks: tuple[int, int, int, int] | None = None,
    ):
        r = self.use_randh128 if use_randh is None else use_randh
        if r:
            if rot_masks is not None:
                self.lh4.launch_h4_randh128_keyed_fp16(
                    src_p, dst_p, m, k,
                    rot_masks[0], rot_masks[1], rot_masks[2], rot_masks[3], st,
                )
            else:
                self.lh4.launch_h4_randh128_fp16(src_p, dst_p, m, k, st)
        else:
            self.lh4.launch_h4_f2chirp128_fp16(src_p, dst_p, m, k, st)

    def _run_256s_b1(self, L: dict, tag: str, x_unrot_p: int, x_rot_p: int, y_p: int, rows: int, k: int, sp: int, st: int):
        wsal = L[f"{tag}_wsal"]
        cidx = L[f"{tag}_cidx"]
        rm = L.get(f"{tag}_rot_masks")
        if wsal is not None and cidx is not None:
            # Zero-Leakage Orthogonal Split: mask outlier cols BEFORE Rand-Sign H_128!
            xm_p = self.b_xmask.data_ptr()
            self.lv8.launch_v08_copy_and_mask_u16(xm_p, x_unrot_p, cidx.data_ptr(), 1, k, int(cidx.numel()), st)
            self._rot_fp16(xm_p, x_rot_p, 1, k, st, rot_masks=rm)
        else:
            self._rot_fp16(x_unrot_p, x_rot_p, 1, k, st, rot_masks=rm)
        q1 = L[f"{tag}_q1"]
        is_sc16 = L[f"{tag}_sc16"]
        if is_sc16:
            if q1 is not None:
                self.ld.launch_f2_256s_2p5_sc16_b1(
                    L[f"{tag}_q4"].data_ptr(), q1.data_ptr(), L[f"{tag}_s"].data_ptr(),
                    x_rot_p, y_p, self.tmp_f32.data_ptr(), rows, k, sp, 62, st,
                )
            else:
                self.ld.launch_f2_256s_2b_sc16_b1(
                    L[f"{tag}_q4"].data_ptr(), L[f"{tag}_s"].data_ptr(),
                    x_rot_p, y_p, self.tmp_f32.data_ptr(), rows, k, sp, 62, st,
                )
        elif q1 is not None:
            self.ld.launch_f2_256s_2p5_b1(
                L[f"{tag}_q4"].data_ptr(), q1.data_ptr(), L[f"{tag}_s"].data_ptr(),
                x_rot_p, y_p, self.tmp_f32.data_ptr(), rows, k, sp, 62, st,
            )
        else:
            self.ld.launch_f2_256s_2b_b1(
                L[f"{tag}_q4"].data_ptr(), L[f"{tag}_s"].data_ptr(),
                x_rot_p, y_p, self.tmp_f32.data_ptr(), rows, k, sp, 62, st,
            )
        if wsal is not None and cidx is not None:
            self.lv8.launch_v08_outlier_residual_fp16(
                y_p, x_unrot_p, wsal.data_ptr(), cidx.data_ptr(), 1, rows, k, int(cidx.numel()), st,
            )

    def _decode_b1_graph_body(self):
        st = torch.cuda.current_stream().cuda_stream
        lh4 = self.lh4
        tmp_p = self.tmp_f32.data_ptr()
        bx_p = self.b_x.data_ptr()
        bxn_p = self.b_xn.data_ptr()
        bxr_p = self.b_xrot.data_ptr()
        bqkv_p = self.b_qkv.data_ptr()
        bqrot_p = self.b_qrot.data_ptr()
        battn_p = self.b_attn.data_ptr()
        bo_p = self.b_oproj.data_ptr()
        bgu_p = self.b_gu.data_ptr()
        bact_p = self.b_act.data_ptr()
        bactr_p = self.b_actrot.data_ptr()
        bdn_p = self.b_dn.data_ptr()
        cos_p = self.cos_table.data_ptr()
        sin_p = self.sin_table.data_ptr()
        pos_p = self.cur_pos.data_ptr()

        self._embed_fp16(self.static_tok.data_ptr(), bx_p, 1, st)

        sp_gu = 4 if (2 * self.inter) >= 24000 else 1
        sp_dn = 4 if self.inter >= 16000 else 2

        for i, L in enumerate(self.layers):
            if i == 0:
                lh4.launch_rmsnorm_fp16(bx_p, L["in_norm"].data_ptr(), bxn_p, self.hidden, self.eps, st)
            else:
                lh4.launch_residual_rmsnorm_fp16(bx_p, bdn_p, L["in_norm"].data_ptr(), bxn_p, self.hidden, self.eps, st)
            if L["is_h4"]:
                self._rot_fp16(bxn_p, bxr_p, 1, self.hidden, st, rot_masks=L.get("qkv_rot_masks"))
                lh4.launch_h4_project_fp16(
                    L["qkv_qt"].data_ptr(), L["qkv_s"].data_ptr(), bxr_p,
                    bqkv_p, tmp_p, self.qkv_dim, self.hidden, 1, 1, 4, 1, st,
                )
            else:
                self._run_256s_b1(L, "qkv", bxn_p, bxr_p, bqkv_p, self.qkv_dim, self.hidden, 1, st)

            qb_p = L["qkv_bias"].data_ptr() if L["qkv_bias"] is not None else 0
            lh4.launch_qkv_bias_rope_kv_write_fp16(
                bqkv_p, qb_p, cos_p, sin_p, pos_p,
                bqrot_p, self.k_cache[i].data_ptr(), self.v_cache[i].data_ptr(),
                self.n_q, self.n_kv, self.max_cache_len, self.hd, st,
            )
            lh4.launch_gqa_decode_b1_fp16(
                bqrot_p, self.k_cache[i].data_ptr(), self.v_cache[i].data_ptr(),
                pos_p, battn_p,
                self.n_q, self.n_kv, self.max_cache_len, self.hd, 0, self.attn_scale, st,
            )

            if L["is_h4"]:
                self._rot_fp16(battn_p, bxr_p, 1, self.q_dim, st, rot_masks=L.get("o_rot_masks"))
                lh4.launch_h4_project_fp16(
                    L["o_qt"].data_ptr(), L["o_s"].data_ptr(), bxr_p,
                    bo_p, tmp_p, self.hidden, self.q_dim, 1, 1, 4, 1, st,
                )
            else:
                self._run_256s_b1(L, "o", battn_p, bxr_p, bo_p, self.hidden, self.q_dim, 1, st)

            lh4.launch_residual_rmsnorm_fp16(bx_p, bo_p, L["post_norm"].data_ptr(), bxn_p, self.hidden, self.eps, st)
            if L["is_h4"]:
                self._rot_fp16(bxn_p, bxr_p, 1, self.hidden, st, rot_masks=L.get("gu_rot_masks"))
                lh4.launch_h4_project_fp16(
                    L["gu_qt"].data_ptr(), L["gu_s"].data_ptr(), bxr_p,
                    bgu_p, tmp_p, 2 * self.inter, self.hidden, 1, 1, 8, 2, st,
                )
            else:
                self._run_256s_b1(L, "gu", bxn_p, bxr_p, bgu_p, 2 * self.inter, self.hidden, sp_gu, st)

            lh4.launch_swiglu_fp16(bgu_p, bact_p, self.inter, st)
            if L["is_h4"]:
                self._rot_fp16(bact_p, bactr_p, 1, self.inter, st, rot_masks=L.get("dn_rot_masks"))
                lh4.launch_h4_project_fp16(
                    L["dn_qt"].data_ptr(), L["dn_s"].data_ptr(), bactr_p,
                    bdn_p, tmp_p, self.hidden, self.inter, 1, 4, 4, 1, st,
                )
            else:
                self._run_256s_b1(L, "dn", bact_p, bactr_p, bdn_p, self.hidden, self.inter, sp_dn, st)

        lh4.launch_residual_rmsnorm_fp16(bx_p, bdn_p, self.norm_w.data_ptr(), bxn_p, self.hidden, self.eps, st)
        self._rot_fp16(bxn_p, bxr_p, 1, self.hidden, st, use_randh=self.lm_head_randh128, rot_masks=self.lm_rot_masks)
        lh4.launch_h4_project_fp16(
            self.lm_qt.data_ptr(), self.lm_s.data_ptr(), bxr_p,
            self.static_logits.data_ptr(), tmp_p, self.vocab_size, self.hidden, 1, 1, 8, 2, st,
        )

    def _prefill_linear_h4(self, x_rot: torch.Tensor, qt: torch.Tensor, sc: torch.Tensor, rows: int, k: int) -> torch.Tensor:
        st = torch.cuda.current_stream().cuda_stream
        m = int(x_rot.size(0))
        chunk = (self.prefill_buf.numel() // k // 16) * 16
        if chunk >= rows:
            w = self.prefill_buf[: rows * k].view(rows, k)
            self.lh4.launch_h4_decode_from_tiled_fp16(qt.data_ptr(), sc.data_ptr(), w.data_ptr(), rows, k, st)
            return F.linear(x_rot, w)
        if chunk >= 16 and (rows % 16 == 0):
            qt_rt = qt.view(rows // 16, -1)
            y = torch.empty((m, rows), device=self.device, dtype=torch.float16)
            for r0 in range(0, rows, chunk):
                rc = min(chunk, rows - r0)
                w = self.prefill_buf[: rc * k].view(rc, k)
                qt_sub = qt_rt[r0 // 16 : (r0 + rc) // 16]
                sc_sub = sc[r0 : r0 + rc]
                self.lh4.launch_h4_decode_from_tiled_fp16(qt_sub.data_ptr(), sc_sub.data_ptr(), w.data_ptr(), rc, k, st)
                y[:, r0 : r0 + rc] = F.linear(x_rot, w)
            return y
        y = torch.empty((m, rows), device=self.device, dtype=torch.float16)
        sp, warps, rt = (1, 8, 2) if rows >= 30000 else (1, 4, 1)
        for m0 in range(0, m, 8):
            m1 = min(m, m0 + 8)
            self.lh4.launch_h4_project_fp16(
                qt.data_ptr(), sc.data_ptr(), x_rot[m0:m1].data_ptr(), y[m0:m1].data_ptr(),
                self.tmp_f32.data_ptr(), rows, k, m1 - m0, sp, warps, rt, st,
            )
        return y

    def _prefill_linear_256s(self, L: dict, tag: str, x_unrot: torch.Tensor, x_rot: torch.Tensor, rows: int, k: int) -> torch.Tensor:
        st = torch.cuda.current_stream().cuda_stream
        m = int(x_unrot.size(0))
        q4, q1, sc = L[f"{tag}_q4"], L[f"{tag}_q1"], L[f"{tag}_s"]
        is_sc16 = L[f"{tag}_sc16"]
        wsal, cidx = L[f"{tag}_wsal"], L[f"{tag}_cidx"]
        if wsal is not None and cidx is not None:
            x_masked = torch.empty_like(x_unrot)
            self.lv8.launch_v08_copy_and_mask_u16(x_masked.data_ptr(), x_unrot.data_ptr(), cidx.data_ptr(), m, k, int(cidx.numel()), st)
            x_rot = torch.empty_like(x_unrot)
            self._rot_fp16(x_masked.data_ptr(), x_rot.data_ptr(), m, k, st, rot_masks=L.get(f"{tag}_rot_masks"))
        chunk = (self.prefill_buf.numel() // k // 16) * 16

        def _dec_r(w_ptr: int, r0: int, rc: int):
            if is_sc16:
                if q1 is not None:
                    self.ld.launch_decode_256s_2p5_sc16_rows(q4.data_ptr(), q1.data_ptr(), sc.data_ptr(), w_ptr, r0, rc, k, st)
                else:
                    self.ld.launch_decode_256s_2b_sc16_rows(q4.data_ptr(), sc.data_ptr(), w_ptr, r0, rc, k, st)
            elif q1 is not None:
                self.ld.launch_decode_256s_2p5_rows(q4.data_ptr(), q1.data_ptr(), sc.data_ptr(), w_ptr, r0, rc, k, st)
            else:
                self.ld.launch_decode_256s_2b_rows(q4.data_ptr(), sc.data_ptr(), w_ptr, r0, rc, k, st)

        if chunk >= rows:
            w = self.prefill_buf[: rows * k].view(rows, k)
            _dec_r(w.data_ptr(), 0, rows)
            y = F.linear(x_rot, w)
        else:
            y = torch.empty((m, rows), device=self.device, dtype=torch.float16)
            for r0 in range(0, rows, chunk):
                rc = min(chunk, rows - r0)
                w = self.prefill_buf[: rc * k].view(rc, k)
                _dec_r(w.data_ptr(), r0, rc)
                y[:, r0 : r0 + rc] = F.linear(x_rot, w)
        if wsal is not None and cidx is not None:
            y = y.contiguous()
            self.lv8.launch_v08_outlier_residual_fp16(
                y.data_ptr(), x_unrot.data_ptr(), wsal.data_ptr(), cidx.data_ptr(), m, rows, k, int(cidx.numel()), st,
            )
        return y

    @torch.inference_mode()
    def forward_prefill(self, input_ids: torch.Tensor, return_all_logits: bool = False) -> torch.Tensor:
        """Exact Prefill forward. If return_all_logits=True, returns [S, vocab] FP16 logits for PPL eval."""
        st = torch.cuda.current_stream().cuda_stream
        lh4 = self.lh4
        ids = input_ids.reshape(-1).to(device=self.device, dtype=torch.int64).contiguous()
        n_tok = int(ids.numel())
        h = torch.empty((n_tok, self.hidden), device=self.device, dtype=torch.float16)
        self._embed_fp16(ids.data_ptr(), h.data_ptr(), n_tok, st)
        cos = self.cos_table[:n_tok].unsqueeze(1)
        sin = self.sin_table[:n_tok].unsqueeze(1)

        for i, L in enumerate(self.layers):
            xn = _rmsnorm_fp16(h, L["in_norm"], self.eps).contiguous()
            x_rot = torch.empty_like(xn)
            self._rot_fp16(xn.data_ptr(), x_rot.data_ptr(), n_tok, self.hidden, st, rot_masks=L.get("qkv_rot_masks"))
            if L["is_h4"]:
                qkv = self._prefill_linear_h4(x_rot, L["qkv_qt"], L["qkv_s"], self.qkv_dim, self.hidden)
            else:
                qkv = self._prefill_linear_256s(L, "qkv", xn, x_rot, self.qkv_dim, self.hidden)
            if L["qkv_bias"] is not None:
                qkv.add_(L["qkv_bias"])

            q = qkv[:, : self.q_dim].view(n_tok, self.n_q, self.hd)
            k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(n_tok, self.n_kv, self.hd)
            v = qkv[:, self.q_dim + self.kv_dim :].view(n_tok, self.n_kv, self.hd)
            q = (q * cos + _rotate_half(q) * sin).transpose(0, 1).unsqueeze(0)
            k = (k * cos + _rotate_half(k) * sin).transpose(0, 1)
            v = v.transpose(0, 1)
            if not return_all_logits:
                self.k_cache[i][:, :n_tok, :].copy_(k)
                self.v_cache[i][:, :n_tok, :].copy_(v)

            k_rep = k.unsqueeze(0).repeat_interleave(self.n_q // self.n_kv, dim=1)
            v_rep = v.unsqueeze(0).repeat_interleave(self.n_q // self.n_kv, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=self.attn_scale)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(n_tok, self.q_dim).contiguous()

            a_rot = torch.empty_like(attn_out)
            self._rot_fp16(attn_out.data_ptr(), a_rot.data_ptr(), n_tok, self.q_dim, st, rot_masks=L.get("o_rot_masks"))
            if L["is_h4"]:
                o_out = self._prefill_linear_h4(a_rot, L["o_qt"], L["o_s"], self.hidden, self.q_dim)
            else:
                o_out = self._prefill_linear_256s(L, "o", attn_out, a_rot, self.hidden, self.q_dim)
            h = h + o_out

            xn2 = _rmsnorm_fp16(h, L["post_norm"], self.eps).contiguous()
            x2_rot = torch.empty_like(xn2)
            self._rot_fp16(xn2.data_ptr(), x2_rot.data_ptr(), n_tok, self.hidden, st, rot_masks=L.get("gu_rot_masks"))
            if L["is_h4"]:
                gu = self._prefill_linear_h4(x2_rot, L["gu_qt"], L["gu_s"], 2 * self.inter, self.hidden)
            else:
                gu = self._prefill_linear_256s(L, "gu", xn2, x2_rot, 2 * self.inter, self.hidden)
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate.float()) * up.float()).to(torch.float16).contiguous()
            act_rot = torch.empty_like(act)
            self._rot_fp16(act.data_ptr(), act_rot.data_ptr(), n_tok, self.inter, st, rot_masks=L.get("dn_rot_masks"))
            if L["is_h4"]:
                dn = self._prefill_linear_h4(act_rot, L["dn_qt"], L["dn_s"], self.hidden, self.inter)
            else:
                dn = self._prefill_linear_256s(L, "dn", act, act_rot, self.hidden, self.inter)
            h = h + dn

        if return_all_logits:
            h_all = _rmsnorm_fp16(h, self.norm_w, self.eps).contiguous()
            h_rot = torch.empty_like(h_all)
            self._rot_fp16(h_all.data_ptr(), h_rot.data_ptr(), n_tok, self.hidden, st, use_randh=self.lm_head_randh128, rot_masks=self.lm_rot_masks)
            return self._prefill_linear_h4(h_rot, self.lm_qt, self.lm_s, self.vocab_size, self.hidden)

        h_last = _rmsnorm_fp16(h[-1:, :], self.norm_w, self.eps).contiguous()
        self._rot_fp16(h_last.data_ptr(), self.b_xrot.data_ptr(), 1, self.hidden, st, use_randh=self.lm_head_randh128, rot_masks=self.lm_rot_masks)
        lh4.launch_h4_project_fp16(
            self.lm_qt.data_ptr(), self.lm_s.data_ptr(), self.b_xrot.data_ptr(),
            self.static_logits.data_ptr(), self.tmp_f32.data_ptr(), self.vocab_size, self.hidden, 1, 1, 8, 2, st,
        )
        return self.static_logits[0]

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, eos_ids: set[int], max_new_tokens: int = 256, repetition_penalty: float = 1.05):
        prompt_len = int(input_ids.numel())
        if prompt_len + max_new_tokens >= self.max_cache_len:
            max_new_tokens = max(1, self.max_cache_len - prompt_len - 1)

        seen_set = set(input_ids.reshape(-1).tolist())
        seen_buf = torch.empty((self.max_cache_len,), device=self.device, dtype=torch.int64)
        init_seen = torch.tensor(sorted(seen_set), device=self.device, dtype=torch.int64)
        n_seen = int(init_seen.numel())
        seen_buf[:n_seen].copy_(init_seen)

        def _pick_next(logits_1d: torch.Tensor) -> int:
            nonlocal n_seen
            if repetition_penalty != 1.0 and n_seen > 0:
                idx = seen_buf[:n_seen]
                sel = logits_1d.index_select(0, idx).float()
                pen = torch.where(sel < 0, sel * repetition_penalty, sel / repetition_penalty).to(logits_1d.dtype)
                logits_1d.index_copy_(0, idx, pen)
            tok_id = int(torch.argmax(logits_1d).item())
            if tok_id not in seen_set and n_seen < self.max_cache_len:
                seen_set.add(tok_id)
                seen_buf[n_seen] = tok_id
                n_seen += 1
            return tok_id

        generated: list[int] = []
        t0 = time.perf_counter()
        logits0 = self.forward_prefill(input_ids, return_all_logits=False)
        next_tok = _pick_next(logits0)
        t_pre = time.perf_counter() - t0
        if next_tok in eos_ids:
            return [next_tok], t_pre, 0.0
        generated.append(next_tok)
        cur_p = prompt_len

        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            self.static_tok.fill_(next_tok)
            self.cur_pos.fill_(cur_p)
            self.graph.replay()
            next_tok = _pick_next(self.static_logits[0])
            generated.append(next_tok)
            cur_p += 1
            if next_tok in eos_ids:
                break
        torch.cuda.synchronize()
        t_dec = time.perf_counter() - t_dec0
        return generated, t_pre, t_dec
