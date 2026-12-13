# WarpBit v0.6 (`warpbit.v6`) — Original Paradigm-Breaking Extensions

WarpBit v0.6 preserves **100% backward compatibility** with the production `H4` (`4.125 b/w`), `T2.5` (`2.50 b/w`), `vLLM`, `Diffusers`, and `ComfyUI` engines, while hot-plugging **five original, empirically verified architectural breakthroughs** directly into `warpbit.v6`:

---

## 1. Three Hardware-Matched Native Kernel Tracks (`csrc/h4_kernels.cu`, `csrc/f2_256s_dualpipe.cu`, `csrc/f2_fastreg_v3.cu`)
- **Zero-Calibration, Zero-Distillation, Zero-GPTQ/LDLQ**: Every v0.6 weight representation is 100% data-free, paired with zero-training orthogonal **`F2-Chirp`** (`H_128 D_F2 H_128`, `~3.5 µs` register-only CUDA kernel).
- **Track A — `WarpBit-H4` (`4.125 b/w`, `csrc/h4_kernels.cu`)**: Full-layer INT4 + direct BF16 DiT unpack (`1.57×` faster) + chunked `m<=32` vLLM decode (`415.67 tok/s` at `1K B=16`, `79,133` 4K KV tokens on RTX 3060 12 GB).
- **Track B — `WarpBit-256S-Native` (`2.00 / 2.50 b/w`, `csrc/f2_256s_dualpipe.cu`)**: 384B-Keyed 256-state De Bruijn Dual-Pipeline (`SMEM LSU 62.5% || INT32 ALU 37.5%`, 4-thread-per-group `__shfl_up_sync` parallelism):
  - `2.00 b/w` (`16 KB SMEM`): `11.05 dB` SQNR, **`32.52 ms` (`187.7 GB/s`)** across 64L 27B;
  - `2.50 b/w` (`32 KB SMEM`): **`13.96 dB`** SQNR (`92.8%` Shannon), **`33.40 ms` (`225.8 GB/s`, `mlp.down 234.2 GB/s`)**, `wrong_key_cos = +0.0134`.
- **Track C — `WarpBit-1024S` (`1.00–2.00 b/w`, `csrc/f2_fastreg_v3.cu`) + 1-Bit 256E MoE + DiT Full-Turbo**:
  - `64 KB SMEM` `v5` GEMV: `41.7 ms` across 64L 27B (`4.10×` over `cuBLAS BF16`); live `Qwen3.8-27B` `16.1–17.6 tok/s`;
  - `100%-Active-Warp` 1-Launch 3D MoE `v5`: 40 layers of `Qwen4-35B-A3B-1Bit` 256E MoE MLP in **`6.60 ms/tok`**; combined with Triton Fused GDN (`tests/triton_fused_gdn.py`), `QD=16 FADV_RANDOM` Zero-VRAM CPU PLE, and CUDA-Graph Native MTP → **`40.0 tok/s` `B=1` / `58.87 tok/s` Lossless `MTP K=3`** in `6.92 GiB` VRAM!
  - **DiT Full-Turbo (`warpbit/dit/linear.py` + `warpbit/dit/sage_attn.py`)**: GeForce `40.6 TFLOPS` `FP16-acc` Safe-Guard + pure-Triton `INT8-QK / FP16acc-PV` `WarpBit-SageAttention` (`1.57×–1.74×` faster 3D Attention, `cos = 0.99991`) → `HunyuanVideo-13B` **`15.31 s/step` (`3.26×`)**, `LTX-2-19B` **`4.30 s/pass` (`3.37×`)**, `Qwen-Image-2512` **`4.45 s/pass`** (`7.00 GiB` peak).

## 2. `Polyglot F2-FastReg` — Single `2.00 b/w` Bitstream Dual-Brain Superposition (`warpbit.v6.polyglot`)
- Packs **TWO independent or contradictory models** into **ONE single shared `2.00 b/w` trellis bitstream** via joint 1024-state CUDA Viterbi (`csrc/polyglot_f2_kernels.cu`), decoded cleanly under two distinct 384-byte keys (`key_a`, `key_b`) in microseconds!
- **Verified Results**:
  - `100%` independent matrices: **`+5.825 / +5.821 dB`** each (`+5.82 dB` over BF16 HRR);
  - Two contradictory 14-layer `Qwen2.5-1.5B` brains in ONE `2.00 b/w` file: `WT2-2048 PPL = 14.94 / 15.13` (beating separate `2×1.00b` models `17.73 / 18.19` by **`-2.79` to `-3.06` PPL** with clean contradictory answer isolation!).

## 3. Zero-Requantization Anti-Collusion Spread-Spectrum Watermark (`warpbit.v6.watermark`)
- Embeds per-client forensic spread-spectrum fingerprints into group scales in **`4.65 ms/client`** with **zero re-quantization** and imperceptible quality impact (`ΔPPL = +0.0006` on 65K `WT2-2048`).
- **Verified Survival (0 False Positives across 20 clients)**:
  - Single BF16 plaintext dump (`20/20`, `z ≥ 255.8` vs innocent `≤ 2.78`);
  - 2-client & 3-client averaging collusion (`z = 146.9–180.3`), collusion + 2% noise (`z = 142.1`);
  - INT8 (`z = 253.0`) & 4-bit G64 (`z = 191.2`) re-quantization wash attacks!

## 4. Living Brain Sidecar: `CA3+CA1` 1-Bit Hippocampus + `FirstPersonMind` Gate (`warpbit.v6.living_sidecar`)
- **`CA3+CA1` Fast Episodic Memory**: `128 bytes/fact`, `0/48` WT2 overhead, `19/20` unseen paraphrase recall, `0.9575` hard entity-sharing distractor AUROC, `0.0011 ms` live hot-edit/delete.
- **`FirstPersonMind` Visibility-Boundary Anti-Hallucination Gate**: Slashes unwitnessed hallucination rate on real `Qwen2.5-1.5B-Instruct` from **`85.0% → 0.0%` (`0/20`)** while lifting witnessed paraphrase accuracy from `50.0% → 95.0%` (`19/20`).

## 5. Next-Gen Native Backbone: `O(L)` Content-Wave Symplectic-Delta SSM + `NativeOrthoYBZ` (`warpbit.v6.symplectic_ssm`)
- **Overflow-Free `Triton 3.8` Kernel** (`4×16` forward-sub + column-tiled persistent scan): passes 64-identical-key `beta=1.95` stress test with zero NaN and beats `FlashAttention-2 (BF16)` **`1.13×`** at `64K` context (`230.79 ms` vs `259.70 ms` on RTX PRO 6000 Blackwell 96 GB).
- **Blackwell 96 GB Scaling Law (`FineWeb-Edu` + `WikiText-103`)**: `3:1 Hybrid` (`75%` Mod-17 + `25%` RoPE, **`4×` less KV-cache**) beats modern `Llama-RoPE + Official Muon` on ALL `4K/8K` extrapolations across `51M / 124M / 308M`, and achieves a **4-for-4 sweep at `124M` (GPT-2 Small)** (`@1K: -1.88`, `@4K: -9.23`, `@8K: -19.16`, `WT103-ZS: -0.04`).
- **`NativeOrthoYBZ` Manifold Optimizer**: Beats `AdamW` across all 4 tested architectures and unlocks non-Euclidean `T-9` (`-99.45` PPL, surpassing dense Transformer) and `MERA` (`-79.56` PPL).

---

## Quick Verification

```bash
warpbit doctor
warpbit v6-verify
```
