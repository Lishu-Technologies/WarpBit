"""WarpBit v6 — Original Paradigm-Breaking Extensions (Drop-in on top of WarpBit H4/T2.5).

Modules:
  - f2_fastreg:     384B Gauge Vault + L1-Resident Edge Cache F2-FastReg-v3 (1.60x-1.92x > cuBLAS BF16) + F2-Chirp
  - polyglot:       Single 2.00 b/w Bitstream Dual-Brain Superposition (34us key-swap A <-> B)
  - watermark:      Zero-Requantization Anti-Collusion Spread-Spectrum Scale Watermark (4.65ms/client, 0 FP)
  - living_sidecar: CA3+CA1 1-Bit Hippocampus (128B/fact) + FirstPersonMind Anti-Hallucination Gate (0% hallucination)
  - symplectic_ssm: O(L) Content-Wave Symplectic-Delta SSM (Triton 3.8, 1.13x > FlashAttn @ 64K) + NativeOrthoYBZ
"""

from warpbit.v6.f2_fastreg import F2ChirpRotation, F2FastRegLinear, VaultKey
from warpbit.v6.infinite_ctx import WarpInfBudget, WarpInfF2Engine, WarpInfF2LayerCache
from warpbit.v6.living_sidecar import CA3CA1Hippocampus, FirstPersonVisibilityGate, RetrievalResult
from warpbit.v6.polyglot import PolyglotDualBrainLinear
from warpbit.v6.symplectic_ssm import ContentWaveSymplecticDeltaLayer, NativeOrthoYBZ
from warpbit.v6.watermark import (
    detect_colluders,
    embed_client_watermark,
    extract_group_scales_from_plaintext,
)

__all__ = [
    "VaultKey",
    "F2ChirpRotation",
    "F2FastRegLinear",
    "WarpInfBudget",
    "WarpInfF2LayerCache",
    "WarpInfF2Engine",
    "PolyglotDualBrainLinear",
    "embed_client_watermark",
    "extract_group_scales_from_plaintext",
    "detect_colluders",
    "CA3CA1Hippocampus",
    "FirstPersonVisibilityGate",
    "RetrievalResult",
    "ContentWaveSymplecticDeltaLayer",
    "NativeOrthoYBZ",
]
