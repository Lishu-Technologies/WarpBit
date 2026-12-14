"""Zero-Spike Meta-Device Loader for WarpBit-DiT checkpoints (Diffusers & ComfyUI)."""

from __future__ import annotations

import gc
import json
import struct
from pathlib import Path

import torch
import torch.nn as nn

from .linear import WarpBitH4DiTLinear, WarpBitT25DiTLinear, WarpBitT25_1024SDiTLinear, WarpBitV6F2DiTLinear

_ST_DTYPE_MAP = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}


class StreamingSafetensorsReader:
    """Zero-mmap, O(1)-RAM safetensors reader using direct file seek/read."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        raw_hdr = self._fp.read(hlen)
        hdr = json.loads(raw_hdr.decode("utf-8"))
        self._data_base = 8 + hlen
        self._meta = {k: v for k, v in hdr.items() if k != "__metadata__"}

    def keys(self) -> list[str]:
        return list(self._meta.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        info = self._meta[key]
        dtype = _ST_DTYPE_MAP[info["dtype"]]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        nbytes = end - start
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype)
        self._fp.seek(self._data_base + start)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            n = self._fp.readinto(mv[got:])
            if not n:
                raise EOFError(f"Unexpected EOF reading {key} from {self.path}")
            got += n
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)

    def __enter__(self) -> "StreamingSafetensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self._fp.close()


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for p in dotted_name.split("."):
        cur = getattr(cur, p)
    return cur


def _infer_quantized_modules(weight_map: dict[str, str], mode: str) -> set[str]:
    """Detect all quantized linear prefixes (supports h4, h4_chirp, t25, t25_1024s, v6_f2_x10!)."""
    out: set[str] = set()
    for suf in (".h4_qt", ".t25_u4", ".t1024_p", ".f2_p"):
        for k in weight_map:
            if k.endswith(suf):
                out.add(k[: -len(suf)])
    return out


def _has_submodule_parent(root: nn.Module, dotted_name: str) -> bool:
    parts = dotted_name.split(".")
    cur = root
    for p in parts[:-1]:
        if not hasattr(cur, p):
            return False
        cur = getattr(cur, p)
    return hasattr(cur, parts[-1])


def patch_dit_module_from_safetensors(
    model: nn.Module,
    ckpt_dir: str | Path,
    device: str | torch.device = "cuda",
    raw_dtype: torch.dtype = torch.bfloat16,
    key_remap: dict[str, str] | None = None,
    ignore_missing: bool = False,
) -> dict:
    """Replace quantized nn.Linear layers on `model` (even if initialized on meta device!)
    with WarpBitH4DiTLinear / WarpBitT25DiTLinear and stream weights directly onto `device`.

    Peak host RAM during loading is near zero; peak VRAM is strictly the quantized footprint!
    """
    ckpt = Path(ckpt_dir)
    meta = json.loads((ckpt / "warpbit_dit_meta.json").read_text(encoding="utf-8"))
    mode = meta["mode"]
    use_f2_chirp = meta.get("rotation") == "f2_chirp" or mode in ("h4_chirp", "v6_f2_x10")
    f2_bits = int(meta.get("f2_bits") or 4)
    weight_map: dict[str, str] = meta["weight_map"]
    shards = meta["shards"]

    vault_path = ckpt / "vault_key_384b.json"
    if vault_path.exists():
        from ..v6 import VaultKey
        from .linear import _SCRATCH
        vk = json.loads(vault_path.read_text(encoding="utf-8"))
        VaultKey(
            name=vk["name"],
            p_ord=torch.tensor(vk["p_ord"], dtype=torch.uint8),
            p_pos=torch.tensor(vk["p_pos"], dtype=torch.uint8),
            c_phi=torch.tensor(vk["c_phi"], dtype=torch.int64),
            digest=torch.tensor(vk["digest"], dtype=torch.uint8),
        ).upload_to_gpu(device)
        _SCRATCH.reset_f2_edge_cache()

    # Build optional remapped view (e.g. ComfyUI key prefix -> Diffusers key prefix)
    def map_key(k: str) -> str:
        if key_remap is None:
            return k
        return key_remap.get(k, k)

    q_prefixes = _infer_quantized_modules(weight_map, mode)

    # Step 1: Identify all quantized linear layers and swap nn.Linear -> WarpBit*DiTLinear on target device
    # We inspect shapes lazily per shard so we don't allocate meta bloat.
    swapped: set[str] = set()
    by_shard: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        by_shard.setdefault(sh, []).append(k)

    # Check which quantized modules have biases
    has_bias_set = {
        k[: -len(".bias")]
        for k in weight_map
        if k.endswith(".bias") and k[: -len(".bias")] in q_prefixes
    }

    # Materialize any remaining non-quantized parameters/buffers that are still on meta device
    target_device = torch.device(device)
    loaded_raw_keys: set[str] = set()

    for sh in shards:
        keys = by_shard.get(sh, [])
        with StreamingSafetensorsReader(ckpt / sh) as f:
            # First pass in shard: instantiate quantized modules for any scales present (supports mixed H4 + T2.5-1024S!)
            for k in keys:
                if k.endswith(".h4_s"):
                    prefix = k[: -len(".h4_s")]
                    mprefix = map_key(prefix)
                    if ignore_missing and not _has_submodule_parent(model, mprefix):
                        continue
                    if mprefix not in swapped:
                        s_t = f.get_tensor(k)
                        rows, groups = int(s_t.shape[0]), int(s_t.shape[1])
                        in_f = groups * 128
                        mod = WarpBitH4DiTLinear(
                            in_features=in_f,
                            out_features=rows,
                            has_bias=(prefix in has_bias_set),
                            device=target_device,
                            use_f2_chirp=use_f2_chirp,
                        )
                        _set_submodule(model, mprefix, mod)
                        swapped.add(mprefix)
                elif k.endswith(".f2_sc"):
                    prefix = k[: -len(".f2_sc")]
                    mprefix = map_key(prefix)
                    if ignore_missing and not _has_submodule_parent(model, mprefix):
                        continue
                    if mprefix not in swapped:
                        s_t = f.get_tensor(k)
                        rows, groups = int(s_t.shape[0]), int(s_t.shape[1])
                        in_f = groups * 128
                        mod = WarpBitV6F2DiTLinear(
                            in_features=in_f,
                            out_features=rows,
                            bits=f2_bits,
                            has_bias=(prefix in has_bias_set),
                            device=target_device,
                        )
                        _set_submodule(model, mprefix, mod)
                        swapped.add(mprefix)
                elif k.endswith(".t25_s"):
                    prefix = k[: -len(".t25_s")]
                    mprefix = map_key(prefix)
                    if ignore_missing and not _has_submodule_parent(model, mprefix):
                        continue
                    if mprefix not in swapped:
                        s_t = f.get_tensor(k)
                        rows, groups = int(s_t.shape[0]), int(s_t.shape[1])
                        in_f = groups * 128
                        mod = WarpBitT25DiTLinear(
                            in_features=in_f,
                            out_features=rows,
                            has_bias=(prefix in has_bias_set),
                            device=target_device,
                        )
                        _set_submodule(model, mprefix, mod)
                        swapped.add(mprefix)
                elif k.endswith(".t1024_sc"):
                    prefix = k[: -len(".t1024_sc")]
                    mprefix = map_key(prefix)
                    if ignore_missing and not _has_submodule_parent(model, mprefix):
                        continue
                    if mprefix not in swapped:
                        s_t = f.get_tensor(k)
                        rows, groups = int(s_t.shape[0]), int(s_t.shape[1])
                        in_f = groups * 128
                        mod = WarpBitT25_1024SDiTLinear(
                            in_features=in_f,
                            out_features=rows,
                            has_bias=(prefix in has_bias_set),
                            device=target_device,
                        )
                        _set_submodule(model, mprefix, mod)
                        swapped.add(mprefix)

            # Second pass in shard: load all tensors directly to target_device
            for k in keys:
                # Quantized buffer?
                handled = False
                for suf in (".h4_qt", ".h4_s", ".t25_u4", ".t25_u1", ".t25_s", ".t1024_p", ".t1024_s0", ".t1024_sc", ".f2_p", ".f2_s0", ".f2_sc"):
                    if k.endswith(suf):
                        prefix = k[: -len(suf)]
                        mprefix = map_key(prefix)
                        if ignore_missing and mprefix not in swapped:
                            handled = True
                            break
                        t = f.get_tensor(k)
                        buf_name = suf[1:]
                        mod = _get_submodule(model, mprefix)
                        getattr(mod, buf_name).copy_(t.to(target_device, non_blocking=True))
                        handled = True
                        break
                if handled:
                    continue

                # Bias belonging to a quantized linear?
                if k.endswith(".bias") and k[: -len(".bias")] in q_prefixes:
                    mprefix = map_key(k[: -len(".bias")])
                    if ignore_missing and mprefix not in swapped:
                        continue
                    t = f.get_tensor(k)
                    mod = _get_submodule(model, mprefix)
                    mod.bias.copy_(t.to(device=target_device, dtype=torch.float16, non_blocking=True))
                    continue

                # Protected raw parameter or buffer
                mk = map_key(k)
                parts = mk.split(".")
                if ignore_missing and len(parts) > 1 and not _has_submodule_parent(model, ".".join(parts[:-1])):
                    continue
                if ignore_missing and not _has_submodule_parent(model, mk):
                    continue
                t = f.get_tensor(k)
                mod = _get_submodule(model, ".".join(parts[:-1])) if len(parts) > 1 else model
                attr = parts[-1]
                # Preserve fp32 for numerically sensitive modules (e.g. Wan's _keep_in_fp32_modules)
                keep_fp32_names = getattr(model, "_keep_in_fp32_modules", ()) or ()
                is_keep_fp32 = any(kn in mk for kn in keep_fp32_names)
                if t.is_floating_point() and is_keep_fp32:
                    t_dev = t.to(device=target_device, dtype=torch.float32)
                elif t.is_floating_point() and t.ndim >= 2:
                    t_dev = t.to(device=target_device, dtype=raw_dtype)
                elif t.is_floating_point():
                    t_dev = t.to(device=target_device, dtype=raw_dtype if t.dtype != torch.float32 else torch.float32)
                else:
                    t_dev = t.to(device=target_device)

                if attr in mod._parameters:
                    mod._parameters[attr] = nn.Parameter(t_dev, requires_grad=False)
                elif attr in mod._buffers:
                    mod._buffers[attr] = t_dev
                else:
                    setattr(mod, attr, nn.Parameter(t_dev, requires_grad=False))
                loaded_raw_keys.add(mk)

        gc.collect()

    # Re-materialize & move non-persistent buffers (e.g. WanRotaryPosEmbed freqs) to target_device!
    if hasattr(model, "rope"):
        # Recompute exact RoPE frequency tables if any buffer was created on meta/cpu
        rope_mod = model.rope
        has_meta = any(b.device.type == "meta" for b in rope_mod.buffers())
        if has_meta:
            rope_cls = type(rope_mod)
            new_rope = rope_cls(
                rope_mod.attention_head_dim,
                rope_mod.patch_size,
                rope_mod.max_seq_len,
            ).to(device=target_device)
            model.rope = new_rope
        else:
            model.rope = rope_mod.to(device=target_device)

    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            mod = _get_submodule(model, ".".join(parts[:-1])) if len(parts) > 1 else model
            mod._buffers[parts[-1]] = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
        elif buf.device != target_device:
            parts = name.split(".")
            mod = _get_submodule(model, ".".join(parts[:-1])) if len(parts) > 1 else model
            mod._buffers[parts[-1]] = buf.to(device=target_device)

    torch.cuda.synchronize()
    return {
        "mode": mode,
        "swapped_linears": len(swapped),
        "loaded_protected_tensors": len(loaded_raw_keys),
        "allocated_gib": round(torch.cuda.memory_allocated(target_device) / 1024**3, 3),
    }


def load_warpbit_dit_into_module(
    model_cls: type[nn.Module],
    ckpt_dir: str | Path,
    device: str | torch.device = "cuda",
    raw_dtype: torch.dtype = torch.bfloat16,
    config_dir: str | Path | None = None,
    config_dict: dict | None = None,
    key_remap: dict[str, str] | None = None,
    ignore_missing: bool = False,
) -> tuple[nn.Module, dict]:
    """Instantiate a Diffusers DiT model on meta device (0 RAM) and load WarpBit-DiT weights onto GPU."""
    from accelerate import init_empty_weights

    if config_dict is not None:
        config = config_dict
    else:
        cfg_path = Path(config_dir) if config_dir is not None else Path(ckpt_dir)
        config = model_cls.load_config(str(cfg_path))
    with init_empty_weights():
        model = model_cls.from_config(config)
    info = patch_dit_module_from_safetensors(
        model, ckpt_dir, device=device, raw_dtype=raw_dtype,
        key_remap=key_remap, ignore_missing=ignore_missing,
    )
    model.eval()
    return model, info
