"""Official WarpBit v0.6 / v0.7 Checkpoint Catalog & Dual-Hub (ModelScope / HuggingFace) Resolver.

Allows developers and integrators to reference any of the 29 official checkpoints via short
aliases (e.g. `qwen3.8-27b`, `glm5.3-v0.7`, `deepseek-v4.1`, `flux2-t2.5`), full HF/MS repo IDs,
or local filesystem paths.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ModelEntry:
    alias: str
    repo_name: str
    category: str  # flagship | llm | omni | image | video
    track: str
    eff_bitrate: str
    weights_gib: str
    min_vram_gb: int
    summary: str

    @property
    def hf_repo(self) -> str:
        return f"Jugan1996/{self.repo_name}"

    @property
    def ms_repo(self) -> str:
        return f"jugan96/{self.repo_name}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hf_repo"] = self.hf_repo
        d["ms_repo"] = self.ms_repo
        return d


CATALOG: tuple[ModelEntry, ...] = (
    # --- 5 Data-Center HBM & Multi-GPU Flagships ---
    ModelEntry("deepseek-v4.1", "DeepSeek-V4.1-Flash-1214-WarpBit-v0.7-T2.0", "flagship", "v0.7 T2.0", "2.003 b/w", "134.80 GiB (+97.3G CPU)", 160, "763B MoE, WT2 PPL 4.53, 8x DCU 212.7 tok/s (2x763B)"),
    ModelEntry("glm5.3-v0.7", "GLM-5.3-Flash-WarpBit-v0.7-T2.0", "flagship", "v0.7 T2.0", "2.006 b/w", "76.37 GiB", 96, "328B MoE, 1x 96G 46.8 tok/s, WT2 PPL 5.43"),
    ModelEntry("glm5.3-t1.5", "GLM-5.3-Flash-WarpBit-T1.5", "flagship", "v0.6 T1.5", "1.75 b/w", "67.33 GiB", 80, "328B MoE, 1x 96G 49.5 tok/s, WT2 PPL 9.20"),
    ModelEntry("qwen3.8-185b", "Qwen3.8-Flash-Next-WarpBit-T2.0", "flagship", "v0.6 T2.0", "2.25 b/w", "35.96 GiB (+26.8G PLE)", 48, "185B MoE, 1x 96G 77.5 tok/s, WT2 PPL 4.00"),
    ModelEntry("qwen3.5-122b", "Qwen3.5-122B-A10B-WarpBit-T1.5", "flagship", "v0.6 T1.5", "1.75 b/w", "26.92 GiB", 32, "125B MoE, 1x 96G 105.1 tok/s, AMD W7900D 38.6 tok/s"),

    # --- 9 Consumer LLM & Hybrid MoE (8-24 GB GPUs) ---
    ModelEntry("nemotron-30b-t2.5", "Nemotron-Cascade-3-30B-A3B-WarpBit-T2.5", "llm", "v0.9 T2.5+H4", "2.50 b/w", "10.72 GiB (0G Emb)", 12, "30B Hybrid Mamba-2+MoE on 12 GB, L4 114.5 tok/s, GSM8K-30 90%"),
    ModelEntry("nemotron-30b-h4", "Nemotron-Cascade-3-30B-A3B-WarpBit-H4", "llm", "v0.9 H4+BF16", "4.125 b/w", "17.48 GiB (0G Emb)", 24, "30B Hybrid Mamba-2+MoE lossless Mamba/Attn, L4 58.3 tok/s, WT2 9.26"),
    ModelEntry("qwen3.5-9b", "Qwen3.5-9B-WarpBit-H4", "llm", "H4-Chirp", "4.125 b/w", "4.30 GiB", 8, "RTX 3060 415.7 tok/s (B=16), WT2 PPL 9.60"),
    ModelEntry("qwen3.8-27b", "Qwen3.8-27B-WarpBit-v6", "llm", "256S Dual-Pipe", "2.50 b/w", "8.14 GiB", 12, "27B dense on 12 GB, 22.4 tok/s, WT2 PPL 8.13"),
    ModelEntry("gemma4-31b", "Gemma-4-31B-it-WarpBit-v6", "llm", "256S Dual-Pipe", "2.50 b/w", "9.63 GiB", 12, "31B dense on 12 GB, 18.2 tok/s"),
    ModelEntry("qwen4-t1.5", "Qwen4-35B-A3B-WarpBit-T1.5", "llm", "1024S T1.5", "1.75 b/w", "8.84 GiB", 12, "56.8B MoE + MTP up to 60.3 tok/s, WT2 PPL 9.90"),
    ModelEntry("qwen4-1bit", "Qwen4-35B-A3B-WarpBit-1Bit", "llm", "1024S 1Bit", "1.25 b/w", "6.92 GiB", 8, "56.8B MoE + MTP up to 58.9 tok/s, 920K Tier-1 KV"),
    ModelEntry("qwen3-coder-30b", "Qwen3-Coder-30B-A3B-WarpBit-T1.5", "llm", "1024S T1.5", "1.75 b/w", "6.66 GiB", 8, "30B coding MoE, 8.53x shrink, 8 GB GPU ready"),
    ModelEntry("glm4.7-flash", "GLM-4.7-Flash-WarpBit-T1.5", "llm", "1024S T1.5", "1.75 b/w", "7.02 GiB", 8, "30B MLA+MoE, 7.93x shrink, 8 GB GPU ready"),

    # --- 1 Omni Audio + Text ---
    ModelEntry("qwen3-omni-30b", "Qwen3-Omni-30B-A3B-WarpBit-T1.5", "omni", "4-Tier T1.5", "1.75 b/w", "9.36 GiB", 12, "35.3B Audio+Text Omni on 12 GB, 23.0 tok/s"),

    # --- 6 Image DiTs ---
    ModelEntry("flux2-t2.5", "FLUX.2-dev-WarpBit-T2.5", "image", "v6 F2-X10", "2.50 b/w", "8.97 GiB", 12, "32.2B Image DiT on 12 GB, 11.35 s/pass, cos 0.99948"),
    ModelEntry("flux2-h4", "FLUX.2-dev-WarpBit-H4", "image", "H4-Chirp", "4.125 b/w", "15.71 GiB", 24, "32.2B Image DiT on 24 GB RTX 4090, 2.28 s/pass"),
    ModelEntry("minimax-h3-h4", "MiniMax-H3-Image-WarpBit-H4", "image", "H4-Chirp", "4.125 b/w", "16.06 GiB", 24, "33.1B Image DiT on 24 GB RTX 4090, 0.79 s/pass"),
    ModelEntry("minimax-h3-t2.5", "MiniMax-H3-Image-WarpBit-T2.5", "image", "v6 F2-X10", "2.50 b/w", "9.54 GiB", 12, "33.1B Image DiT on 12 GB, 13.25 s/pass"),
    ModelEntry("qwen-image-t2.5", "Qwen-Image-2512-WarpBit-T2.5", "image", "v6 F2-X10", "2.50 b/w", "6.40 GiB", 8, "20B Image DiT, 8 GB GPU ready, 4.45 s/pass"),
    ModelEntry("qwen-image-h4", "Qwen-Image-2512-WarpBit-H4", "image", "H4-Chirp", "4.125 b/w", "10.08 GiB", 12, "20B Image DiT on 12 GB, 10.85 s/step"),

    # --- 10 Video & Audio+Video DiTs ---
    ModelEntry("ltx2.5-t2.5", "LTX-2.5-22B-WarpBit-T2.5", "video", "v6 F2-X10", "2.50 b/w", "6.48 GiB", 8, "22B Audio+Video, 8 GB ready, 4.32 s/pass"),
    ModelEntry("ltx2.5-h4", "LTX-2.5-22B-WarpBit-H4", "video", "H4-Chirp", "4.125 b/w", "9.77 GiB", 24, "22B Audio+Video on RTX 4090, 0.91 s/pass"),
    ModelEntry("wan2.2-i2v-t2.5", "Wan2.2-I2V-A14B-WarpBit-T2.5", "video", "v6 F2-X10", "2.50 b/w", "4.56 GiB/exp", 12, "27B MoE I2V on 12 GB, 25.67 s/pass"),
    ModelEntry("wan2.2-i2v-h4", "Wan2.2-I2V-A14B-WarpBit-H4", "video", "H4-Chirp", "4.125 b/w", "7.26 GiB/exp", 24, "27B MoE I2V on RTX 4090, 5.36 s/pass"),
    ModelEntry("wan2.2-t2v-t2.5", "Wan2.2-T2V-A14B-WarpBit-T2.5", "video", "v6 F2-X10", "2.50 b/w", "4.57 GiB/exp", 12, "27B MoE T2V on 12 GB, 26.87 s/pass"),
    ModelEntry("wan2.2-t2v-h4", "Wan2.2-T2V-A14B-WarpBit-H4", "video", "H4-Chirp", "4.125 b/w", "7.25 GiB/exp", 12, "27B MoE T2V on 12 GB, 68.69 s/pass"),
    ModelEntry("ltx2-t2.5", "LTX-2-19B-WarpBit-T2.5", "video", "v6 F2-X10", "2.50 b/w", "6.22 GiB", 8, "19B Audio+Video, 8 GB ready, 4.30 s/pass"),
    ModelEntry("ltx2-h4", "LTX-2-19B-WarpBit-H4", "video", "H4-Chirp", "4.125 b/w", "9.64 GiB", 12, "19B Audio+Video on 12 GB, 6.62 s/pass"),
    ModelEntry("hunyuan-t2.5", "HunyuanVideo-13B-WarpBit-T2.5", "video", "v6 F2-X10", "2.50 b/w", "4.94 GiB", 8, "13B Video DiT, 8 GB ready, 15.31 s/step"),
    ModelEntry("hunyuan-h4", "HunyuanVideo-13B-WarpBit-H4", "video", "H4-Chirp", "4.125 b/w", "6.72 GiB", 12, "13B Video DiT on 12 GB, 46.66 s/step"),
)

_BY_ALIAS: dict[str, ModelEntry] = {m.alias.lower(): m for m in CATALOG}
_BY_REPO: dict[str, ModelEntry] = {m.repo_name.lower(): m for m in CATALOG}


def list_catalog(category: str = "all") -> list[ModelEntry]:
    cat = category.strip().lower()
    if cat in ("", "all"):
        return list(CATALOG)
    return [m for m in CATALOG if m.category == cat]


def resolve_model_spec(spec: str) -> ModelEntry | None:
    """Resolve an alias, `Jugan1996/...`, `jugan96/...`, or bare repo name to a `ModelEntry`."""
    key = spec.strip().rstrip("/")
    low = key.lower()
    if low in _BY_ALIAS:
        return _BY_ALIAS[low]
    if low in _BY_REPO:
        return _BY_REPO[low]
    if "/" in low:
        tail = low.split("/", 1)[1]
        if tail in _BY_REPO:
            return _BY_REPO[tail]
    return None


def default_cache_dir() -> Path:
    return Path(os.environ.get("WARPBIT_CACHE_DIR", str(Path.home() / ".cache" / "warpbit" / "models")))


def pull_model(
    spec: str,
    *,
    source: str = "auto",
    local_dir: str | Path | None = None,
) -> Path:
    """Download a WarpBit checkpoint from ModelScope (`ms`) or HuggingFace (`hf`).

    `source="auto"` checks `WARPBIT_MIRROR` env var (`ms` or `hf`), then prefers ModelScope
    if `modelscope` is installed, otherwise falls back to `huggingface_hub`.
    """
    p = Path(spec)
    if p.is_dir():
        return p.resolve()

    entry = resolve_model_spec(spec)
    repo_name = entry.repo_name if entry is not None else spec.split("/")[-1]
    hf_id = entry.hf_repo if entry is not None else spec
    ms_id = entry.ms_repo if entry is not None else spec

    target = Path(local_dir) if local_dir else (default_cache_dir() / repo_name)
    target.mkdir(parents=True, exist_ok=True)

    src = source.strip().lower()
    if src == "auto":
        env_src = os.environ.get("WARPBIT_MIRROR", "").strip().lower()
        if env_src in ("ms", "modelscope"):
            src = "ms"
        elif env_src in ("hf", "huggingface"):
            src = "hf"
        else:
            try:
                import modelscope  # noqa: F401
                src = "ms"
            except ImportError:
                src = "hf"

    if src in ("ms", "modelscope"):
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download
        except ImportError as exc:
            raise RuntimeError("`modelscope` is not installed. Run `pip install modelscope` or pass `--source hf`.") from exc
        out = ms_download(model_id=ms_id, local_dir=str(target))
        return Path(out).resolve()

    if src in ("hf", "huggingface"):
        try:
            from huggingface_hub import snapshot_download as hf_download
        except ImportError as exc:
            raise RuntimeError("`huggingface_hub` is not installed. Run `pip install huggingface_hub` or pass `--source ms`.") from exc
        out = hf_download(repo_id=hf_id, local_dir=str(target))
        return Path(out).resolve()

    raise ValueError(f"Unsupported download source '{source}'. Expected 'auto', 'ms', or 'hf'.")
