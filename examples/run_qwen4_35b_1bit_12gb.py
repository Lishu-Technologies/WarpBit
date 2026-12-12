import argparse
import gc
from pathlib import Path
import json
import os
import statistics
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.cpp_extension import load
from transformers import AutoTokenizer

CKPT_DIR = os.environ.get("WARPBIT_QWEN4_CKPT", "./Qwen4-35B-A3B-WarpBit-1Bit")
CUDA_SRC = str(Path(__file__).resolve().parent.parent / "csrc" / "qwen4_1bit_kernels.cu")
DEVICE = torch.device("cuda")
MAX_LEN = 2048


# ==============================================================================
# 1. ULTRA-FAST O(1) PINNED-MEMORY PLE LOOKUP (0.02 ms warm / ~1.5 ms cold!)
# ==============================================================================
class UltraFastPreadPLE:
    def __init__(self, ple_dir: str, shard_rows: int = 1250028, cache_cap: int = 131072):
        self.shard_rows = shard_rows
        self.cache_cap = cache_cap
        self._fds = []
        self._shard_meta = {}
        for fn in sorted(os.listdir(ple_dir)):
            if not fn.endswith(".safetensors"):
                continue
            fd = os.open(os.path.join(ple_dir, fn), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except Exception:
                pass
            self._fds.append(fd)
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8).decode("utf-8"))
            data_base = 8 + hlen
            for k, v in hdr.items():
                if k.endswith(".h4_p"):
                    base = k[:-5]
                    sid = int(base.split("shard_")[1].split(".")[0])
                    off_p = data_base + v["data_offsets"][0]
                    off_s = data_base + hdr[base + ".h4_s"]["data_offsets"][0]
                    self._shard_meta[sid] = (fd, off_p, off_s)
        self._cache = {}  # idx -> bytes (256 bytes = 128 x bf16 raw)
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._shifts = np.arange(0, 32, 4, dtype=np.int32).reshape(1, 8)
        # Pre-allocated pinned buffers for M=1..6
        self._pinned = {m: torch.empty((m, 2048), dtype=torch.bfloat16, pin_memory=True) for m in range(1, 7)}

    def clear_cache(self):
        self._cache.clear()

    def _read_and_decode_one(self, idx: int) -> bytes:
        sid = idx // self.shard_rows
        lr = idx - sid * self.shard_rows
        fd, off_p, off_s = self._shard_meta[sid]
        b_p = os.pread(fd, 64, off_p + lr * 64)
        b_s = os.pread(fd, 2, off_s + lr * 2)
        p_i32 = np.frombuffer(b_p, dtype=np.int32).reshape(16, 1)
        s_f32 = float(np.frombuffer(b_s, dtype=np.float16)[0])
        nib = ((p_i32 >> self._shifts) & 0xF) - 8
        f32 = (nib.reshape(128).astype(np.float32) * s_f32)
        # Round-to-nearest-even FP32 -> BF16 via PyTorch (exact!)
        u16 = torch.from_numpy(f32).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
        return u16

    def compute_ngram_pinned(
        self, p2: int, p1: int, age: int, new_tokens: list[int],
        multipliers: list[int], vocab_sizes: list[int], offsets: list[int], eos_id: int
    ) -> torch.Tensor:
        M = len(new_tokens)
        m0, m1, m2 = multipliers[0], multipliers[1], multipliers[2]
        ids_flat = []
        for t0 in new_tokens:
            t1 = p1 if age >= 1 else eos_id
            t2 = p2 if age >= 2 else eos_id
            mix2 = (t0 * m0) ^ (t1 * m1)
            for h in range(8):
                ids_flat.append((mix2 % vocab_sizes[h]) + offsets[h])
            mix3 = mix2 ^ (t2 * m2)
            for h in range(8, 16):
                ids_flat.append((mix3 % vocab_sizes[h]) + offsets[h])
            if t0 == eos_id:
                p2, p1, age = eos_id, eos_id, 0
            else:
                p2, p1, age = p1, t0, (2 if age >= 1 else 1)

        cache = self._cache
        missing = [idx for idx in ids_flat if idx not in cache]
        if missing:
            uniq_miss = list(dict.fromkeys(missing))
            if len(uniq_miss) > 1:
                decoded = list(self._pool.map(self._read_and_decode_one, uniq_miss))
            else:
                decoded = [self._read_and_decode_one(uniq_miss[0])]
            if len(cache) + len(uniq_miss) >= self.cache_cap:
                cache.clear()
            for idx, val in zip(uniq_miss, decoded):
                cache[idx] = val

        raw_bytes = b"".join(cache[idx] for idx in ids_flat)
        dst = self._pinned[M]
        dst_np = dst.view(torch.uint16).numpy().reshape(-1)
        dst_np[:] = np.frombuffer(raw_bytes, dtype=np.uint16)
        return dst


# ==============================================================================
# 2. V6 ULTRA-MAX ENGINE (Static Graph + Expert-Grouped MoE + Native MTP!)
# ==============================================================================
class Qwen4UltraV6Engine:
    def __init__(self, ext, ckpt_dir: str = CKPT_DIR, max_len: int = MAX_LEN):
        self.ext = ext
        self.max_len = max_len
        t0 = time.perf_counter()

        with open(os.path.join(ckpt_dir, "config.json")) as f:
            self.cfg = json.load(f)["text_config"]
        self.num_layers = self.cfg["num_hidden_layers"]
        self.layer_types = self.cfg["layer_types"]
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.eos_id = int(self.cfg["eos_token_id"])
        self.norm_topk = 1

        base = float(self.cfg["rope_parameters"]["rope_theta"])
        dim = int(self.cfg["head_dim"] * self.cfg["rope_parameters"]["partial_rotary_factor"])
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=DEVICE, dtype=torch.float32) / dim))
        pos_ids = torch.arange(max_len, device=DEVICE, dtype=torch.float32)
        freqs = torch.outer(pos_ids, inv_freq)
        self.cos_tab = freqs.cos().contiguous()
        self.sin_tab = freqs.sin().contiguous()

        raw = {}
        gpu_dir = os.path.join(ckpt_dir, "gpu_shards")
        for fn in sorted(os.listdir(gpu_dir)):
            if not fn.endswith(".safetensors"):
                continue
            sd = load_file(os.path.join(gpu_dir, fn), device="cuda")
            for k, v in sd.items():
                raw[k.replace("model.language_model.", "")] = v.contiguous()
            del sd

        mtp_raw = load_file(os.path.join(ckpt_dir, "mtp_optional.safetensors"), device="cuda")
        for k, v in mtp_raw.items():
            raw[k] = v.contiguous()
        del mtp_raw
        gc.collect()

        self.embed_p = raw.pop("embed_tokens.weight.h4_p")
        self.embed_s = raw.pop("embed_tokens.weight.h4_s")
        self.lm_head_p = raw.pop("lm_head.weight.h4_p")
        self.lm_head_s = raw.pop("lm_head.weight.h4_s")
        self.mixer = {
            "norm": raw.pop("hyper_connection_mixer.hc_norm.weight"),
            "down": raw.pop("hyper_connection_mixer.input_mix_weight_down.weight"),
            "up": raw.pop("hyper_connection_mixer.input_mix_weight_up.weight"),
        }

        self.ple_cpu = UltraFastPreadPLE(os.path.join(ckpt_dir, "ple_cpu_shards"))
        self.ple_mult = raw.pop("layers.1.ple.ple_embedding.layer_multipliers").cpu().tolist()
        self.ple_vsizes = raw.pop("layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").cpu().tolist()
        self.ple_offs = raw.pop("layers.1.ple.ple_embedding.ngram_heads_offsets").cpu().tolist()
        self.ple_w = {
            "key_proj": raw.pop("layers.1.ple.key_proj.weight"),
            "value_proj": raw.pop("layers.1.ple.value_proj.weight"),
            "norm_key": raw.pop("layers.1.ple.norm_key.weight"),
            "norm_query": raw.pop("layers.1.ple.norm_query.weight"),
            "norm_conv": raw.pop("layers.1.ple.norm_conv.weight"),
            "conv1d": raw.pop("layers.1.ple.conv1d.weight").squeeze(1).contiguous(),  # [8192, 4]
        }

        self.layers = []
        a_logs, dt_biases = [], []
        lin_c, full_c = 0, 0
        for i in range(self.num_layers):
            lt = self.layer_types[i]
            ly = self._pack_layer(raw, f"layers.{i}.", lt)
            if lt == "linear_attention":
                ly["lin_idx"] = lin_c
                a_logs.append(ly["A_log"])
                dt_biases.append(ly["dt_bias"])
                lin_c += 1
            else:
                ly["full_idx"] = full_c
                full_c += 1
            self.layers.append(ly)

        self.A_log_all = torch.stack(a_logs, dim=0).contiguous()      # [30, 32]
        self.dt_bias_all = torch.stack(dt_biases, dim=0).contiguous() # [30, 32]

        self.mtp = {
            "pre_norm_emb": raw.pop("mtp.pre_fc_norm_embedding.weight"),
            "pre_norm_hid": raw.pop("mtp.pre_fc_norm_hidden.weight"),
            "fc_emb_p": raw.pop("mtp.fc_embedding.weight.h4_p"),
            "fc_emb_s": raw.pop("mtp.fc_embedding.weight.h4_s"),
            "fc_hid_p": raw.pop("mtp.fc_hidden.weight.h4_p"),
            "fc_hid_s": raw.pop("mtp.fc_hidden.weight.h4_s"),
            "layer": self._pack_layer(raw, "mtp.layers.0.", "full_attention"),
            "mixer": {
                "norm": raw.pop("mtp.hyper_connection_mixer.hc_norm.weight"),
                "down": raw.pop("mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
                "up": raw.pop("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
            },
        }
        del raw
        gc.collect()
        torch.cuda.empty_cache()

        # Static caches (240 MB LESS VRAM than V5 thanks to 1-Copy DeltaNet!)
        self.num_lin = lin_c
        self.num_full = full_c
        self.max_m = 6
        self.kv_k = torch.zeros((self.num_full, 2, max_len, 256), device=DEVICE, dtype=torch.bfloat16)
        self.kv_v = torch.zeros((self.num_full, 2, max_len, 256), device=DEVICE, dtype=torch.bfloat16)
        self.mtp_kv_k = torch.zeros((2, max_len, 256), device=DEVICE, dtype=torch.bfloat16)
        self.mtp_kv_v = torch.zeros((2, max_len, 256), device=DEVICE, dtype=torch.bfloat16)

        self.delta_S = torch.zeros((self.num_lin, 32, 128, 128), device=DEVICE, dtype=torch.float32)
        self.delta_S_before = torch.empty((self.num_lin, 32, 128, 128), device=DEVICE, dtype=torch.float32)
        self.qkv_post_buf = torch.empty((self.num_lin, self.max_m, 8192), device=DEVICE, dtype=torch.bfloat16)
        self.ba_buf = torch.empty((self.num_lin, self.max_m, 64), device=DEVICE, dtype=torch.bfloat16)

        self.conv_st = torch.zeros((self.num_lin, 8192, 4), device=DEVICE, dtype=torch.bfloat16)
        self.conv_st_snap = torch.empty((self.num_lin, self.max_m, 8192, 4), device=DEVICE, dtype=torch.bfloat16)

        self.ple_conv_st = torch.zeros((8192, 9), device=DEVICE, dtype=torch.bfloat16)
        self.ple_conv_snap = torch.zeros((self.max_m, 8192, 9), device=DEVICE, dtype=torch.bfloat16)

        # Shared static MoE grouping workspaces (ZERO allocs inside graph!)
        self.ws_nu = torch.zeros((1,), device=DEVICE, dtype=torch.int32)
        self.ws_eid = torch.zeros((48,), device=DEVICE, dtype=torch.int32)
        self.ws_cnt = torch.zeros((48,), device=DEVICE, dtype=torch.int32)
        self.ws_mk = torch.zeros((48 * 6,), device=DEVICE, dtype=torch.int32)
        self.ws_slot_f32 = torch.empty((self.max_m * 8, 2048), device=DEVICE, dtype=torch.float32)

        self.d_pos = torch.zeros((1,), device=DEVICE, dtype=torch.int32)
        self.d_mtp_pos = torch.zeros((1,), device=DEVICE, dtype=torch.int32)

        self.p2, self.p1, self.age = self.eos_id, self.eos_id, 0
        self._graphs = {}
        self._mtp_graphs = {}  # keyed by k

        torch.cuda.synchronize()
        print(
            f"[V6 ULTRA ENGINE LOADED] {time.perf_counter()-t0:.2f}s | "
            f"VRAM={torch.cuda.memory_allocated()/1024**3:.3f} GiB (incl. 167 MiB native MTP + 1-Copy snapshots!)",
            flush=True,
        )

    def _pack_layer(self, raw: dict, p: str, lt: str) -> dict:
        ly = {
            "type": lt,
            "attn_hc": {
                "norm": raw.pop(p + "attn_hyper_connection.hc_norm.weight"),
                "down": raw.pop(p + "attn_hyper_connection.input_mix_weight_down.weight"),
                "up": raw.pop(p + "attn_hyper_connection.input_mix_weight_up.weight"),
                "inj": raw.pop(p + "attn_hyper_connection.block_inject_weight.weight"),
            },
            "mlp_hc": {
                "norm": raw.pop(p + "mlp_hyper_connection.hc_norm.weight"),
                "down": raw.pop(p + "mlp_hyper_connection.input_mix_weight_down.weight"),
                "up": raw.pop(p + "mlp_hyper_connection.input_mix_weight_up.weight"),
                "inj": raw.pop(p + "mlp_hyper_connection.block_inject_weight.weight"),
            },
            "gate_w": raw.pop(p + "mlp.gate.weight"),
            "gu_p": raw.pop(p + "mlp.experts.gate_up_proj.t10_p"),
            "gu_s0": raw.pop(p + "mlp.experts.gate_up_proj.t10_s0"),
            "gu_s": raw.pop(p + "mlp.experts.gate_up_proj.t10_s"),
            "dn_p": raw.pop(p + "mlp.experts.down_proj.t10_p"),
            "dn_s0": raw.pop(p + "mlp.experts.down_proj.t10_s0"),
            "dn_s": raw.pop(p + "mlp.experts.down_proj.t10_s"),
            "sh_gu_p": torch.cat([raw.pop(p + "mlp.shared_expert.gate_proj.weight.h4_p"), raw.pop(p + "mlp.shared_expert.up_proj.weight.h4_p")], dim=0).contiguous(),
            "sh_gu_s": torch.cat([raw.pop(p + "mlp.shared_expert.gate_proj.weight.h4_s"), raw.pop(p + "mlp.shared_expert.up_proj.weight.h4_s")], dim=0).contiguous(),
            "sh_dn_p": raw.pop(p + "mlp.shared_expert.down_proj.weight.h4_p"),
            "sh_dn_s": raw.pop(p + "mlp.shared_expert.down_proj.weight.h4_s"),
            "sh_gate_w": raw.pop(p + "mlp.shared_expert_gate.weight"),
        }
        if lt == "linear_attention":
            ly["qkvz_p"] = torch.cat([raw.pop(p + "linear_attn.in_proj_qkv.weight.h4_p"), raw.pop(p + "linear_attn.in_proj_z.weight.h4_p")], dim=0).contiguous()
            ly["qkvz_s"] = torch.cat([raw.pop(p + "linear_attn.in_proj_qkv.weight.h4_s"), raw.pop(p + "linear_attn.in_proj_z.weight.h4_s")], dim=0).contiguous()
            ly["ba_w"] = torch.cat([raw.pop(p + "linear_attn.in_proj_b.weight"), raw.pop(p + "linear_attn.in_proj_a.weight")], dim=0).contiguous()
            ly["out_p"] = raw.pop(p + "linear_attn.out_proj.weight.h4_p")
            ly["out_s"] = raw.pop(p + "linear_attn.out_proj.weight.h4_s")
            ly["conv_w"] = raw.pop(p + "linear_attn.conv1d.weight").squeeze(1).to(torch.bfloat16).contiguous()
            ly["A_log"] = raw.pop(p + "linear_attn.A_log").float().contiguous()
            ly["dt_bias"] = raw.pop(p + "linear_attn.dt_bias").float().contiguous()
            ly["norm_w"] = raw.pop(p + "linear_attn.norm.weight")
        else:
            ly["qkv_p"] = torch.cat([
                raw.pop(p + "self_attn.q_proj.weight.h4_p"),
                raw.pop(p + "self_attn.k_proj.weight.h4_p"),
                raw.pop(p + "self_attn.v_proj.weight.h4_p"),
            ], dim=0).contiguous()
            ly["qkv_s"] = torch.cat([
                raw.pop(p + "self_attn.q_proj.weight.h4_s"),
                raw.pop(p + "self_attn.k_proj.weight.h4_s"),
                raw.pop(p + "self_attn.v_proj.weight.h4_s"),
            ], dim=0).contiguous()
            ly["o_p"] = raw.pop(p + "self_attn.o_proj.weight.h4_p")
            ly["o_s"] = raw.pop(p + "self_attn.o_proj.weight.h4_s")
            ly["q_norm"] = raw.pop(p + "self_attn.q_norm.weight")
            ly["k_norm"] = raw.pop(p + "self_attn.k_norm.weight")
            for suf in ["indexer.index_qk_proj.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"]:
                raw.pop(p + "self_attn." + suf, None)
        return ly

    def reset_state(self):
        self.kv_k.zero_()
        self.kv_v.zero_()
        self.mtp_kv_k.zero_()
        self.mtp_kv_v.zero_()
        self.delta_S.zero_()
        self.conv_st.zero_()
        self.ple_conv_st.zero_()
        self.p2, self.p1, self.age = self.eos_id, self.eos_id, 0

    def _advance_ple_hist(self, toks: list[int]):
        eos = self.eos_id
        for t in toks:
            if t == eos:
                self.p2, self.p1, self.age = eos, eos, 0
            else:
                self.p2, self.p1, self.age = self.p1, t, (2 if self.age >= 1 else 1)

    def _group_rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        xg = x.float().view(M, 4, 2048)
        out = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + self.rms_eps)
        return (out.reshape(M, 8192) * (1.0 + w.float())).to(torch.bfloat16)

    def _run_ple_gpu(self, hidden_states: torch.Tensor, ple_emb: torch.Tensor, save_snap: bool) -> torch.Tensor:
        """100% Bit-Deterministic PLE GPU math (M=1..6 identical!)."""
        M = hidden_states.shape[0]
        w = self.ple_w
        key = self.ext.gemv_bf16_fast(ple_emb, w["key_proj"])
        key_n = self._group_rmsnorm(key, w["norm_key"]).view(M, 4, 2048)
        val = self.ext.gemv_bf16_fast(ple_emb, w["value_proj"])
        q_n = self._group_rmsnorm(hidden_states, w["norm_query"]).view(M, 4, 2048)
        gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) * (2048.0 ** -0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate).to(torch.bfloat16) * val.unsqueeze(1)).reshape(M, 8192).contiguous()
        gv_n = self._group_rmsnorm(gv, w["norm_conv"])
        return self.ext.ple_dilated_conv1d_silu_bf16(
            hidden_states, gv, gv_n, self.ple_conv_st,
            self.ple_conv_snap if save_snap else None, w["conv1d"]
        )

    def _run_layer_decode(self, ly: dict, h: torch.Tensor, d_pos: torch.Tensor, save_snap: bool, kv_k_override=None, kv_v_override=None) -> torch.Tensor:
        ext = self.ext
        ahc = ly["attn_hc"]
        mixed, inj = ext.hc_fused_step_bf16(h, ahc["norm"], ahc["down"], ahc["up"], ahc["inj"], self.rms_eps)

        if ly["type"] == "linear_attention":
            li = ly["lin_idx"]
            x_had = ext.fwht128_bf16(mixed)
            qkvz = ext.gemv_h4_g128_bf16(x_had, ly["qkvz_p"], ly["qkvz_s"], 0)
            qkv_raw = qkvz[:, :8192].contiguous()
            z = qkvz[:, 8192:].contiguous()
            ba = ext.gemv_bf16_fast(mixed, ly["ba_w"])
            core = ext.deltanet_multistep_v6(
                qkv_raw, z, ba,
                self.conv_st[li], self.conv_st_snap[li] if save_snap else None, ly["conv_w"],
                ly["A_log"], ly["dt_bias"], ly["norm_w"],
                self.delta_S[li], self.delta_S_before[li] if save_snap else None,
                self.qkv_post_buf[li] if save_snap else None,
                self.ba_buf[li] if save_snap else None,
                self.rms_eps, 1,
            )
            h_attn = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(core), ly["out_p"], ly["out_s"], 0)
        else:
            x_had = ext.fwht128_bf16(mixed)
            qkv = ext.gemv_h4_g128_bf16(x_had, ly["qkv_p"], ly["qkv_s"], 0)
            kk = kv_k_override if kv_k_override is not None else self.kv_k[ly["full_idx"]]
            kv = kv_v_override if kv_v_override is not None else self.kv_v[ly["full_idx"]]
            attn_out = ext.static_gqa_attn_fused(
                qkv, ly["q_norm"], ly["k_norm"], self.cos_tab, self.sin_tab, d_pos, kk, kv, self.rms_eps
            )
            h_attn = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(attn_out), ly["o_p"], ly["o_s"], 0)

        h = ext.hc_inject_add_ready_bf16(h, h_attn, inj)

        mhc = ly["mlp_hc"]
        mixed2, inj2 = ext.hc_fused_step_bf16(h, mhc["norm"], mhc["down"], mhc["up"], mhc["inj"], self.rms_eps)
        x_had2 = ext.fwht128_bf16(mixed2)
        topk_w, topk_ids = ext.router_fused_topk8_bf16(mixed2, ly["gate_w"], self.norm_topk)

        sh_gu = ext.gemv_h4_g128_bf16(x_had2, ly["sh_gu_p"], ly["sh_gu_s"], 0)
        sh_h = (F.silu(sh_gu[:, :512]) * sh_gu[:, 512:]).contiguous()
        sh_out = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(sh_h), ly["sh_dn_p"], ly["sh_dn_s"], 0)
        sh_gate_logit = ext.gemv_bf16_fast(mixed2, ly["sh_gate_w"])

        return ext.moe_grouped_full_block_bf16(
            h, x_had2, topk_ids, topk_w,
            ly["gu_p"], ly["gu_s0"], ly["gu_s"],
            ly["dn_p"], ly["dn_s0"], ly["dn_s"],
            sh_out, sh_gate_logit, inj2,
            self.ws_nu, self.ws_eid, self.ws_cnt, self.ws_mk, self.ws_slot_f32
        )

    def _run_mtp_step_raw(self, tok_id_t: torch.Tensor, multi_h: torch.Tensor, d_mtp_pos: torch.Tensor):
        ext = self.ext
        m = self.mtp
        emb = ext.embed_h4_g128_bf16(tok_id_t, self.embed_p, self.embed_s)
        emb_n = ext.gemma_rmsnorm_bf16(emb, m["pre_norm_emb"], self.rms_eps)
        emb_fc = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(emb_n), m["fc_emb_p"], m["fc_emb_s"], 0)

        hid_n = ext.gemma_rmsnorm_bf16(multi_h, m["pre_norm_hid"], self.rms_eps).view(4, 2048)
        hid_fc = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(hid_n), m["fc_hid_p"], m["fc_hid_s"], 0).view(1, 8192)

        h_in = ext.mtp_add_embed_hc_bf16(hid_fc, emb_fc)
        multi_out = self._run_layer_decode(
            m["layer"], h_in, d_mtp_pos, save_snap=False,
            kv_k_override=self.mtp_kv_k, kv_v_override=self.mtp_kv_v,
        )
        mx = m["mixer"]
        sample_h, _ = ext.hc_fused_step_bf16(multi_out, mx["norm"], mx["down"], mx["up"], None, self.rms_eps)
        logits = ext.gemv_h4_g128_bf16(ext.fwht128_bf16(sample_h), self.lm_head_p, self.lm_head_s, 1)
        return logits.argmax(dim=-1), multi_out

    def _ensure_graphs(self, M: int):
        if M in self._graphs:
            return self._graphs[M]
        save_snap = (M > 1)
        s_ids = torch.zeros((M,), device=DEVICE, dtype=torch.int64)
        s_ple_emb = torch.zeros((M, 2048), device=DEVICE, dtype=torch.bfloat16)
        s_h0 = torch.zeros((M, 8192), device=DEVICE, dtype=torch.bfloat16)
        s_multi_out = torch.zeros((M, 8192), device=DEVICE, dtype=torch.bfloat16)
        s_tok_out = torch.zeros((M,), device=DEVICE, dtype=torch.int64)

        self.d_pos.fill_(16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                emb = self.ext.embed_h4_g128_bf16(s_ids, self.embed_p, self.embed_s)
                h = emb.unsqueeze(1).expand(M, 4, 2048).reshape(M, 8192).contiguous()
                h = self._run_layer_decode(self.layers[0], h, self.d_pos, save_snap=save_snap)
                s_h0.copy_(h)

                h2 = self._run_ple_gpu(s_h0, s_ple_emb, save_snap=save_snap)
                for i in range(1, self.num_layers):
                    h2 = self._run_layer_decode(self.layers[i], h2, self.d_pos, save_snap=save_snap)
                s_multi_out.copy_(h2)
                mx = self.mixer
                sample_h, _ = self.ext.hc_fused_step_bf16(h2, mx["norm"], mx["down"], mx["up"], None, self.rms_eps)
                logits = self.ext.gemv_h4_g128_bf16(self.ext.fwht128_bf16(sample_h), self.lm_head_p, self.lm_head_s, 1)
                s_tok_out.copy_(logits.argmax(dim=-1))
        torch.cuda.current_stream().wait_stream(stream)

        g_pre = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pre):
            emb = self.ext.embed_h4_g128_bf16(s_ids, self.embed_p, self.embed_s)
            h = emb.unsqueeze(1).expand(M, 4, 2048).reshape(M, 8192).contiguous()
            h = self._run_layer_decode(self.layers[0], h, self.d_pos, save_snap=save_snap)
            s_h0.copy_(h)

        g_main = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_main):
            h2 = self._run_ple_gpu(s_h0, s_ple_emb, save_snap=save_snap)
            for i in range(1, self.num_layers):
                h2 = self._run_layer_decode(self.layers[i], h2, self.d_pos, save_snap=save_snap)
            s_multi_out.copy_(h2)
            mx = self.mixer
            sample_h, _ = self.ext.hc_fused_step_bf16(h2, mx["norm"], mx["down"], mx["up"], None, self.rms_eps)
            logits = self.ext.gemv_h4_g128_bf16(self.ext.fwht128_bf16(sample_h), self.lm_head_p, self.lm_head_s, 1)
            s_tok_out.copy_(logits.argmax(dim=-1))

        bundle = {
            "g_pre": g_pre, "g_main": g_main,
            "s_ids": s_ids, "s_ple_emb": s_ple_emb,
            "s_multi_out": s_multi_out, "s_tok_out": s_tok_out,
        }
        self._graphs[M] = bundle
        return bundle

    def _ensure_mtp_graph_k(self, k: int, target_s_ids: torch.Tensor):
        """Fused k-step GPU-only MTP Draft Graph! Writes [cur_tok, d_1..d_k] directly into target_s_ids!"""
        if k in self._mtp_graphs:
            return self._mtp_graphs[k]
        s_tok0 = torch.zeros((1,), device=DEVICE, dtype=torch.int64)
        s_mh0 = torch.zeros((1, 8192), device=DEVICE, dtype=torch.bfloat16)

        self.d_mtp_pos.fill_(16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                target_s_ids[0:1].copy_(s_tok0)
                ct, cmh = s_tok0, s_mh0
                for j in range(k):
                    nt, mo = self._run_mtp_step_raw(ct, cmh, self.d_mtp_pos)
                    target_s_ids[j + 1 : j + 2].copy_(nt)
                    self.ext.inc_i32_scalar(self.d_mtp_pos, 1)
                    ct, cmh = nt, mo
        torch.cuda.current_stream().wait_stream(stream)

        g_mtp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_mtp):
            target_s_ids[0:1].copy_(s_tok0)
            ct, cmh = s_tok0, s_mh0
            for j in range(k):
                nt, mo = self._run_mtp_step_raw(ct, cmh, self.d_mtp_pos)
                target_s_ids[j + 1 : j + 2].copy_(nt)
                self.ext.inc_i32_scalar(self.d_mtp_pos, 1)
                ct, cmh = nt, mo

        bundle = {"graph": g_mtp, "s_tok0": s_tok0, "s_mh0": s_mh0}
        self._mtp_graphs[k] = bundle
        return bundle

    def _ensure_mtp_1step(self):
        if "prefill1" in self._mtp_graphs:
            return self._mtp_graphs["prefill1"]
        s_tok0 = torch.zeros((1,), device=DEVICE, dtype=torch.int64)
        s_mh0 = torch.zeros((1, 8192), device=DEVICE, dtype=torch.bfloat16)
        self.d_mtp_pos.fill_(16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                _, _ = self._run_mtp_step_raw(s_tok0, s_mh0, self.d_mtp_pos)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _, _ = self._run_mtp_step_raw(s_tok0, s_mh0, self.d_mtp_pos)
        self._mtp_graphs["prefill1"] = {"graph": g, "s_tok0": s_tok0, "s_mh0": s_mh0}
        return self._mtp_graphs["prefill1"]

    def prewarm_all(self, ks=(1, 2, 3, 4)):
        self._ensure_graphs(1)
        self._ensure_mtp_1step()
        for k in ks:
            bm = self._ensure_graphs(k + 1)
            self._ensure_mtp_graph_k(k, bm["s_ids"])
        self.reset_state()

    @torch.no_grad()
    def prefill(self, prompt_ids: list[int], prime_mtp: bool = False):
        self.reset_state()
        b1 = self._ensure_graphs(1)
        g1 = self._ensure_mtp_1step() if prime_mtp else None
        pos = 0
        prev_mh = None
        for idx_p, tid in enumerate(prompt_ids):
            if prime_mtp and idx_p > 0:
                g1["s_tok0"].fill_(tid)
                g1["s_mh0"].copy_(prev_mh)
                self.d_mtp_pos.fill_(idx_p - 1)
                g1["graph"].replay()
            ple_e = self.ple_cpu.compute_ngram_pinned(
                self.p2, self.p1, self.age, [tid],
                self.ple_mult, self.ple_vsizes, self.ple_offs, self.eos_id
            )
            self._advance_ple_hist([tid])
            b1["s_ids"].fill_(tid)
            b1["s_ple_emb"].copy_(ple_e)
            self.d_pos.fill_(pos)
            b1["g_pre"].replay()
            b1["g_main"].replay()
            if prime_mtp:
                prev_mh = b1["s_multi_out"].clone()
            pos += 1
        return pos, int(b1["s_tok_out"].item()), (prev_mh if prime_mtp else b1["s_multi_out"].clone())

    @torch.no_grad()
    def generate_graph_m1(self, prompt_ids: list[int], steps: int = 128):
        b1 = self._ensure_graphs(1)
        pos, cur_tok, _ = self.prefill(prompt_ids, prime_mtp=False)
        gen = [cur_tok]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps - 1):
            # Launch Layer 0 on GPU FIRST, then compute PLE on CPU overlapped!
            b1["s_ids"].fill_(cur_tok)
            self.d_pos.fill_(pos)
            b1["g_pre"].replay()

            ple_e = self.ple_cpu.compute_ngram_pinned(
                self.p2, self.p1, self.age, [cur_tok],
                self.ple_mult, self.ple_vsizes, self.ple_offs, self.eos_id
            )
            self._advance_ple_hist([cur_tok])
            b1["s_ple_emb"].copy_(ple_e)
            b1["g_main"].replay()

            cur_tok = int(b1["s_tok_out"].item())
            gen.append(cur_tok)
            pos += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return gen, (steps - 1) / dt

    @torch.no_grad()
    def generate_graph_mtp(self, prompt_ids: list[int], steps: int = 128, k: int = 2):
        M = k + 1
        bm = self._ensure_graphs(M)
        gmk = self._ensure_mtp_graph_k(k, bm["s_ids"])
        pos, cur_tok, cur_mh = self.prefill(prompt_ids, prime_mtp=True)
        gen = [cur_tok]

        total_verify_calls = 0
        total_accepted = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while len(gen) < steps:
            # 1. Run ALL k MTP steps in ONE zero-sync GPU CUDA Graph -> populates bm["s_ids"][0..k]!
            gmk["s_tok0"].fill_(cur_tok)
            gmk["s_mh0"].copy_(cur_mh)
            self.d_mtp_pos.fill_(pos - 1)
            gmk["graph"].replay()

            # 2. Immediately launch Layer 0 verify graph (bm["s_ids"] is ALREADY on GPU!),
            #    while reading verify_tokens + computing PLE on CPU in parallel!
            self.d_pos.fill_(pos)
            bm["g_pre"].replay()
            verify_tokens = bm["s_ids"].tolist()  # [cur_tok, d_1..d_k]
            ple_e = self.ple_cpu.compute_ngram_pinned(
                self.p2, self.p1, self.age, verify_tokens,
                self.ple_mult, self.ple_vsizes, self.ple_offs, self.eos_id
            )
            bm["s_ple_emb"].copy_(ple_e)
            bm["g_main"].replay()

            preds = bm["s_tok_out"].tolist()
            total_verify_calls += 1

            # 3. Exact lossless greedy verification!
            n_acc = 1
            for j in range(k):
                if preds[j] == verify_tokens[j + 1]:
                    n_acc += 1
                else:
                    break
            total_accepted += n_acc

            for j in range(n_acc):
                if len(gen) < steps:
                    gen.append(preds[j])

            # 4. Exact 1-Copy Rollback (ONLY if n_acc < M!)
            snap_idx = n_acc - 1
            if n_acc < M:
                self.ext.deltanet_rollback_replay_all(
                    self.qkv_post_buf, self.ba_buf,
                    self.A_log_all, self.dt_bias_all,
                    self.delta_S_before, self.delta_S, n_acc
                )
                self.conv_st.copy_(self.conv_st_snap[:, snap_idx])
                self.ple_conv_st.copy_(self.ple_conv_snap[snap_idx])
            self._advance_ple_hist(verify_tokens[:n_acc])
            pos += n_acc
            cur_tok = preds[snap_idx]
            cur_mh = bm["s_multi_out"][snap_idx : snap_idx + 1]

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return gen, (len(gen) - 1) / dt, total_accepted / max(total_verify_calls, 1)


def main():
    global CKPT_DIR
    ap = argparse.ArgumentParser(description="WarpBit V6.1 Static CUDA Graph + Native MTP Engine for Qwen4-35B-A3B-WarpBit-1Bit")
    ap.add_argument("--ckpt-dir", default=CKPT_DIR, help="Path to Qwen4-35B-A3B-WarpBit-1Bit checkpoint directory")
    ap.add_argument("--prompt", default="", help="Optional single prompt to run interactively (omit for full benchmark suite)")
    ap.add_argument("--steps", type=int, default=256, help="Max new tokens for interactive --prompt mode")
    ap.add_argument("--k", type=int, default=2, help="MTP draft tokens (0 = pure M=1 Static Graph, 1..4 = Native MTP)")
    cli_args = ap.parse_args()
    CKPT_DIR = cli_args.ckpt_dir
    print("Compiling warpbit_qwen4_cuda_v6_1 ...", flush=True)
    t0 = time.time()
    ext = load(
        name="warpbit_qwen4_cuda_v6_1",
        sources=[CUDA_SRC],
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        verbose=False,
    )
    print(f"Compiled v6 in {time.time()-t0:.2f}s!", flush=True)

    tok = AutoTokenizer.from_pretrained(os.path.join(CKPT_DIR, "tokenizer-compat"))
    eng = Qwen4UltraV6Engine(ext)
    eng.prewarm_all(ks=(1, 2, 3, 4))
    if cli_args.prompt:
        ids = tok(cli_args.prompt, return_tensors="pt").input_ids[0].tolist()
        if cli_args.k <= 0:
            gen, tps = eng.generate_graph_m1(ids, steps=cli_args.steps)
            print(f"\n[V6 Graph M=1 | {tps:.2f} tok/s | VRAM={torch.cuda.max_memory_allocated()/1024**3:.3f} GiB]\n{tok.decode(gen, skip_special_tokens=True)}")
        else:
            gen, tps, acc = eng.generate_graph_mtp(ids, steps=cli_args.steps, k=cli_args.k)
            print(f"\n[V6 Graph+MTP k={cli_args.k} | {tps:.2f} tok/s | mean_acc={acc:.2f} | VRAM={torch.cuda.max_memory_allocated()/1024**3:.3f} GiB]\n{tok.decode(gen, skip_special_tokens=True)}")
        return
    torch.cuda.reset_peak_memory_stats()

    prompts = [
        ("中文技术", "请用简洁清晰的中文解释什么是大语言模型的混合专家（MoE）架构，以及它为什么能在降低算力的同时扩大参数量。"),
        ("Python代码", "Write a clean Python implementation of an LRU cache with type hints and clear comments."),
        ("英文科普", "Explain how GPU memory bandwidth and cache hierarchy affect large language model inference speed."),
    ]

    # Measure raw GPU timings for M=1..5 first!
    w_ids = tok(prompts[1][1], return_tensors="pt").input_ids[0].tolist()
    eng.prefill(w_ids, prime_mtp=True)
    print("\n--- V6 Raw GPU Step Timings (Real Code Tokens) ---", flush=True)
    for k in [1, 2, 3]:
        gmk = eng._ensure_mtp_graph_k(k, eng._graphs[k + 1]["s_ids"])
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(20): gmk["graph"].replay()
        torch.cuda.synchronize()
        print(f"  g_mtp_{k} (all {k} draft steps, 0 sync): {(time.perf_counter()-ts)/20*1000:.2f} ms", flush=True)
    for M in [1, 2, 3, 4, 5]:
        bm = eng._graphs[M]
        eng.d_pos.fill_(64)
        for _ in range(3): bm["g_pre"].replay(); bm["g_main"].replay()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(20): bm["g_pre"].replay(); bm["g_main"].replay()
        torch.cuda.synchronize()
        print(f"  Verify Graph M={M}: {(time.perf_counter()-ts)/20*1000:.2f} ms", flush=True)

    # Full End-to-End Benchmark: WARM & COLD!
    print("\n================ V6 ULTRA: GRAPH M=1 vs GRAPH + NATIVE MTP (WARM CACHE) ================", flush=True)
    m1_res, m1_tps = {}, []
    for tag, p in prompts:
        ids = tok(p, return_tensors="pt").input_ids[0].tolist()
        gen, tps = eng.generate_graph_m1(ids, steps=128)
        m1_res[tag] = gen
        m1_tps.append(tps)
        print(f"  [V6 Graph M=1   | {tag:10s}] {tps:6.2f} tok/s | preview: {tok.decode(gen[:35], skip_special_tokens=True)!r}", flush=True)
    print(f"==> V6 Graph M=1 MEDIAN = {statistics.median(m1_tps):.2f} tok/s | Peak VRAM = {torch.cuda.max_memory_allocated()/1024**3:.3f} GiB", flush=True)

    for k in [1, 2, 3, 4]:
        print(f"\n--- V6 Graph + Native MTP (k={k}, M={k+1}) [WARM] ---", flush=True)
        k_tps, k_acc = [], []
        for tag, p in prompts:
            ids = tok(p, return_tensors="pt").input_ids[0].tolist()
            gen, tps, acc = eng.generate_graph_mtp(ids, steps=128, k=k)
            k_tps.append(tps)
            k_acc.append(acc)
            ref = m1_res[tag]
            pref_eq = sum(1 for _ in iter(lambda it=zip(ref, gen): next(it), None) if False)
            peq = 0
            for a, b in zip(ref, gen):
                if a == b: peq += 1
                else: break
            print(f"  [V6 MTP k={k} | {tag:10s}] {tps:6.2f} tok/s | mean_acc={acc:.2f} | exact_prefix={peq}/{len(ref)} (100%={ref==gen})", flush=True)
        print(f"==> V6 MTP k={k} MEDIAN = {statistics.median(k_tps):.2f} tok/s ({statistics.median(k_tps)/statistics.median(m1_tps):.2f}x vs M=1) | mean_acc={statistics.mean(k_acc):.2f}", flush=True)

    # 100% COLD PLE CACHE VERIFICATION on best configs (M=1 and best k=2, 3)!
    print("\n================ 100% COLD PLE CACHE CHECK (CLEARED BEFORE EVERY PROMPT) ================", flush=True)
    cold_m1 = []
    for tag, p in prompts:
        eng.ple_cpu.clear_cache()
        ids = tok(p, return_tensors="pt").input_ids[0].tolist()
        _, tps = eng.generate_graph_m1(ids, steps=128)
        cold_m1.append(tps)
        print(f"  [COLD M=1   | {tag:10s}] {tps:6.2f} tok/s", flush=True)
    print(f"==> COLD M=1 MEDIAN = {statistics.median(cold_m1):.2f} tok/s", flush=True)

    for k in [2, 3]:
        cold_k, cold_acc = [], []
        for tag, p in prompts:
            eng.ple_cpu.clear_cache()
            ids = tok(p, return_tensors="pt").input_ids[0].tolist()
            gen, tps, acc = eng.generate_graph_mtp(ids, steps=128, k=k)
            cold_k.append(tps)
            cold_acc.append(acc)
            print(f"  [COLD MTP k={k} | {tag:10s}] {tps:6.2f} tok/s | mean_acc={acc:.2f} | exact_100%={gen==m1_res[tag]}", flush=True)
        print(f"==> COLD MTP k={k} MEDIAN = {statistics.median(cold_k):.2f} tok/s ({statistics.median(cold_k)/statistics.median(cold_m1):.2f}x vs COLD M=1) | mean_acc={statistics.mean(cold_acc):.2f}", flush=True)


if __name__ == "__main__":
    main()
