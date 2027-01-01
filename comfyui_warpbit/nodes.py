# SPDX-License-Identifier: Apache-2.0
"""ComfyUI custom nodes for zero-compile WarpBit GGUF model execution (NVIDIA & AMD).

Exposes:
  - `WarpBitLoaderGGUF`: loads WarpBit non-standard GGUF v3 diffusion checkpoints
    (Wan2.2 I2V, Z-Image-Turbo, ACE-Step) directly into ComfyUI using the prebuilt
    native GPU runtime (`warpbit_consumer_*.dll` on Windows, `libwarpbit_consumer_*.so` on Linux).
  - `WarpBitRuntimeLoRALoader`: attaches standard LoRA `.safetensors` files at runtime
    without dequantizing or merging compressed base weights.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure sibling `python/` package is importable when cloned directly into ComfyUI/custom_nodes/
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if _PY_ROOT.is_dir() and str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from warpbit_runtime.adapters import create_torch_linear_module  # noqa: E402
from warpbit_runtime.gguf_loader import load_gguf_tensors_for_runtime, parse_gguf_v3  # noqa: E402
from warpbit_runtime.loader import ConsumerRuntime  # noqa: E402

_GLOBAL_RUNTIME: Optional[ConsumerRuntime] = None


def _get_shared_runtime() -> ConsumerRuntime:
    global _GLOBAL_RUNTIME
    if _GLOBAL_RUNTIME is None:
        _GLOBAL_RUNTIME = ConsumerRuntime(auto_download=True)
    return _GLOBAL_RUNTIME


def _list_gguf_files() -> List[str]:
    try:
        import folder_paths  # type: ignore

        found: List[str] = []
        for folder_key in ("unet_gguf", "unet", "diffusion_models"):
            if folder_key in folder_paths.folder_names_and_paths:
                for fn in folder_paths.get_filename_list(folder_key):
                    if fn.lower().endswith(".gguf") and fn not in found:
                        found.append(fn)
        return sorted(found) if found else ["(place .gguf in ComfyUI/models/unet/)"]
    except ImportError:
        return ["(ComfyUI folder_paths unavailable outside ComfyUI)"]


def _resolve_gguf_path(filename: str) -> Path:
    p = Path(filename)
    if p.is_file():
        return p.resolve()
    import folder_paths  # type: ignore

    for folder_key in ("unet_gguf", "unet", "diffusion_models"):
        if folder_key in folder_paths.folder_names_and_paths:
            full = folder_paths.get_full_path(folder_key, filename)
            if full and Path(full).is_file():
                return Path(full).resolve()
    raise FileNotFoundError(f"Could not find WarpBit GGUF '{filename}' in ComfyUI models/unet or diffusion_models.")


def _set_submodule(root_mod, dotted_name: str, new_mod) -> None:
    parts = dotted_name.split(".")
    parent = root_mod
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _map_wan_diffusers_key_to_comfy(key: str) -> str:
    """Translate Diffusers `WanTransformer3DModel` key names to ComfyUI `WanModel` names."""
    direct = {
        "condition_embedder.time_embedder.linear_1": "time_embedding.0",
        "condition_embedder.time_embedder.linear_2": "time_embedding.2",
        "condition_embedder.time_proj": "time_projection.1",
        "condition_embedder.text_embedder.linear_1": "text_embedding.0",
        "condition_embedder.text_embedder.linear_2": "text_embedding.2",
        "proj_out": "head.head",
        "scale_shift_table": "head.modulation",
    }
    for src, dst in direct.items():
        if key == src:
            return dst
        if key.startswith(f"{src}."):
            return dst + key[len(src) :]

    if key.startswith("blocks."):
        remapped = key
        remapped = remapped.replace(".attn1.to_out.0", ".self_attn.o")
        remapped = remapped.replace(".attn1.to_q", ".self_attn.q")
        remapped = remapped.replace(".attn1.to_k", ".self_attn.k")
        remapped = remapped.replace(".attn1.to_v", ".self_attn.v")
        remapped = remapped.replace(".attn1.", ".self_attn.")
        remapped = remapped.replace(".attn2.to_out.0", ".cross_attn.o")
        remapped = remapped.replace(".attn2.to_q", ".cross_attn.q")
        remapped = remapped.replace(".attn2.to_k", ".cross_attn.k")
        remapped = remapped.replace(".attn2.to_v", ".cross_attn.v")
        remapped = remapped.replace(".attn2.add_k_proj", ".cross_attn.k_img")
        remapped = remapped.replace(".attn2.add_v_proj", ".cross_attn.v_img")
        remapped = remapped.replace(".attn2.norm_added_k", ".cross_attn.norm_k_img")
        remapped = remapped.replace(".attn2.", ".cross_attn.")
        remapped = remapped.replace(".ffn.net.0.proj", ".ffn.0")
        remapped = remapped.replace(".ffn.net.2", ".ffn.2")
        remapped = remapped.replace(".scale_shift_table", ".modulation")
        remapped = remapped.replace(".norm2.", ".norm3.")
        if remapped.endswith(".norm2"):
            remapped = remapped[: -len(".norm2")] + ".norm3"
        return remapped

    return key


def _is_wan_diffusers_gguf(parsed) -> bool:
    arch = str(parsed.kv.get("general.architecture", "")).lower()
    if arch.startswith("wan"):
        return any(k.startswith("condition_embedder.") or ".attn1.to_q." in k for k in parsed.tensors)
    return False


def bind_warpbit_linears_into_module(
    model_module,
    gguf_path: str | Path,
    runtime: Optional[ConsumerRuntime] = None,
    device: str = "cuda",
    remap_wan_diffusers: bool = False,
) -> Tuple[int, int]:
    """Bind all quantized linears and dense parameters from a WarpBit GGUF into `model_module`.

    Verifies zero unexpected dense keys and zero lingering `meta` parameters/buffers.
    Returns `(num_quant_bound, num_dense_bound)`.
    """
    import torch

    rt = runtime or _get_shared_runtime()
    parsed, dense_state, quant_linears = load_gguf_tensors_for_runtime(gguf_path, rt, device=device)
    do_wan_remap = bool(remap_wan_diffusers) and _is_wan_diffusers_gguf(parsed)

    def _norm_target(name: str) -> str:
        clean = name[len("diffusion_model.") :] if name.startswith("diffusion_model.") else name
        return _map_wan_diffusers_key_to_comfy(clean) if do_wan_remap else clean

    bound_prefixes: set[str] = set()
    for prefix, spec in quant_linears.items():
        bias_key = f"{prefix}.bias"
        bias_ten = dense_state.pop(bias_key, None)
        if bias_ten is not None:
            bias_ten = bias_ten.to(device=device, dtype=torch.bfloat16 if rt.device_info().has_bf16 else torch.float16)
        wb_lin = create_torch_linear_module(
            runtime=rt,
            tier=spec["tier"],
            out_features=spec["out_features"],
            in_features=spec["in_features"],
            weight_payload=spec["weight_payload"],
            scales=spec["scales"],
            rot_signs=spec["rot_signs"],
            rot_block=spec["rot_block"],
            bias=bias_ten,
        )
        target_name = _norm_target(prefix)
        _set_submodule(model_module, target_name, wb_lin)
        bound_prefixes.add(target_name)

    cleaned_dense: Dict[str, Any] = {}
    for k, v in dense_state.items():
        ck = _norm_target(k)
        cleaned_dense[ck] = v.to(device=device)

    if cleaned_dense:
        load_res = model_module.load_state_dict(cleaned_dense, strict=False, assign=True)
        unexpected = list(load_res.unexpected_keys)
        missing = [
            mk
            for mk in load_res.missing_keys
            if not any(mk.startswith(f"{bp}.") for bp in bound_prefixes)
        ]
        if unexpected:
            raise RuntimeError(f"Unexpected dense GGUF keys not matched in model: {unexpected[:10]}")
        if missing:
            raise RuntimeError(f"Missing uninitialized model keys after GGUF load: {missing[:10]}")

    lingering_meta = [n for n, p in model_module.named_parameters() if getattr(p, "is_meta", False)]
    lingering_meta.extend(n for n, b in model_module.named_buffers() if getattr(b, "is_meta", False))
    if lingering_meta:
        raise RuntimeError(f"Unmaterialized meta tensors remain after GGUF bind: {lingering_meta[:10]}")

    return len(bound_prefixes), len(cleaned_dense)


def attach_safetensors_lora_runtime(
    model_module,
    lora_path: str | Path,
    strength: float = 1.0,
    device: str = "cuda",
) -> int:
    """Attach a LoRA `.safetensors` file onto all matching `WarpBitLinear` layers with zero weight merge."""
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(lora_path), device=device)
    pairs: Dict[str, Dict[str, Any]] = {}
    for key, val in sd.items():
        norm_k = key
        for prefix in ("diffusion_model.", "transformer.", "model."):
            if norm_k.startswith(prefix):
                norm_k = norm_k[len(prefix) :]
        for suffix, role in (
            (".lora_A.weight", "down"),
            (".lora_down.weight", "down"),
            (".lora_B.weight", "up"),
            (".lora_up.weight", "up"),
            (".alpha", "alpha"),
        ):
            if norm_k.endswith(suffix):
                base = norm_k[: -len(suffix)]
                pairs.setdefault(base, {})[role] = val
                break

    attached = 0
    for name, mod in model_module.named_modules():
        if not hasattr(mod, "attach_runtime_lora"):
            continue
        entry = pairs.get(name)
        if not entry:
            # Support attaching Diffusers-named LoRAs onto ComfyUI-named WanModel modules
            for cand_k, cand_v in pairs.items():
                if _map_wan_diffusers_key_to_comfy(cand_k) == name:
                    entry = cand_v
                    break
        if not entry or "down" not in entry or "up" not in entry:
            continue
        down = entry["down"].to(device=device, dtype=torch.bfloat16)
        up = entry["up"].to(device=device, dtype=torch.bfloat16)
        rank = int(down.shape[0])
        alpha_raw = float(entry["alpha"].item()) if "alpha" in entry else float(rank)
        scale = float(strength) * (alpha_raw / max(1, rank))
        mod.attach_runtime_lora(down, up, alpha=scale)
        attached += 1
    return attached


class WarpBitLoaderGGUF:
    """ComfyUI node: load WarpBit compressed GGUF diffusion models with native GPU kernels."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "unet_name": (_list_gguf_files(),),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_unet"
    CATEGORY = "WarpBit"
    TITLE = "WarpBit GGUF Diffusion Loader"

    def load_unet(self, unet_name: str):
        import comfy.model_detection  # type: ignore
        import comfy.model_management as mm  # type: ignore
        import comfy.model_patcher  # type: ignore
        import torch

        gguf_path = _resolve_gguf_path(unet_name)
        rt = _get_shared_runtime()
        dev = str(mm.get_torch_device())

        parsed = parse_gguf_v3(gguf_path)
        is_wan_diff = _is_wan_diffusers_gguf(parsed)
        meta_sd: Dict[str, Any] = {}
        for name, ent in parsed.tensors.items():
            if name.startswith("warpbit."):
                continue
            clean = name[len("diffusion_model.") :] if name.startswith("diffusion_model.") else name
            mapped = _map_wan_diffusers_key_to_comfy(clean) if is_wan_diff else clean
            meta_sd[f"diffusion_model.{mapped}"] = torch.empty(ent.shape, dtype=torch.bfloat16, device="meta")

        model_config = comfy.model_detection.model_config_from_unet(meta_sd, "diffusion_model.")
        if model_config is None:
            raise RuntimeError(
                f"ComfyUI could not infer diffusion architecture from GGUF header '{gguf_path.name}'. "
                "Ensure your ComfyUI version supports this base model (e.g. Wan2.2 / Lumina2 / ACE-Step)."
            )

        with torch.device("meta"):
            model = model_config.get_model(meta_sd, "diffusion_model.")

        n_q, n_d = bind_warpbit_linears_into_module(
            model.diffusion_model,
            gguf_path,
            runtime=rt,
            device=dev,
            remap_wan_diffusers=is_wan_diff,
        )
        print(
            f"[ComfyUI-WarpBit] Loaded {gguf_path.name} -> {n_q} native quantized linears + {n_d} dense tensors "
            f"(runtime={rt.lib_path.name})",
            flush=True,
        )
        patcher = comfy.model_patcher.ModelPatcher(
            model,
            load_device=mm.get_torch_device(),
            offload_device=mm.unet_offload_device(),
        )
        return (patcher,)


class WarpBitRuntimeLoRALoader:
    """ComfyUI node: attach LoRA weights at runtime without merging compressed WarpBit weights."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        try:
            import folder_paths  # type: ignore

            loras = folder_paths.get_filename_list("loras")
        except ImportError:
            loras = ["(place LoRA .safetensors in ComfyUI/models/loras/)"]
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (loras,),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_lora"
    CATEGORY = "WarpBit"
    TITLE = "WarpBit Zero-Merge Runtime LoRA"

    def apply_lora(self, model, lora_name: str, strength_model: float):
        import comfy.model_management as mm  # type: ignore
        import folder_paths  # type: ignore

        lora_path = folder_paths.get_full_path("loras", lora_name)
        if not lora_path:
            raise FileNotFoundError(f"LoRA file '{lora_name}' not found in ComfyUI/models/loras/")
        cloned = model.clone()
        n_attached = attach_safetensors_lora_runtime(
            cloned.model.diffusion_model,
            lora_path,
            strength=float(strength_model),
            device=str(mm.get_torch_device()),
        )
        print(f"[ComfyUI-WarpBit] Attached runtime LoRA '{lora_name}' to {n_attached} layers (zero-merge)", flush=True)
        return (cloned,)


NODE_CLASS_MAPPINGS = {
    "WarpBitLoaderGGUF": WarpBitLoaderGGUF,
    "WarpBitRuntimeLoRALoader": WarpBitRuntimeLoRALoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WarpBitLoaderGGUF": "WarpBit GGUF Diffusion Loader",
    "WarpBitRuntimeLoRALoader": "WarpBit Zero-Merge Runtime LoRA",
}
