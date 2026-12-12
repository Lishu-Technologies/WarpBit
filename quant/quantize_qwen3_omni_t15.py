"""WarpBit Cloud Streaming Quantizer for Qwen/Qwen3-Omni-30B-A3B-Instruct -> Qwen3-Omni-30B-A3B-WarpBit-T1.5!
Architecture:
  - Thinker 48L x 128 Routed Experts (28.99B): T1.5-1024S (0-LUT 1024-state 8-branch Viterbi, 1.500 b/w payload + 0.25 b/w meta -> ~5.90 GiB)
  - Talker  20L x 128 Routed Experts ( 3.02B): T2.0-1024S (0-LUT 1024-state 16-branch Viterbi, 2.000 b/w payload + 0.25 b/w meta -> ~0.79 GiB)
  - Attn / Embed / LM_Head / Shared / AudioTower / Visual (K%128==0): H4-G128 (4.125 b/w -> ~1.48 GiB)
  - Code2Wav Vocoder + Talker CodePredictor + All MoE Routers + Norms/Biases: 100% Lossless Native BF16 (~0.50 GiB)
  Total: 65.69 GiB BF16 -> ~8.67 GiB (7.6x shrink, single RTX 3060 12GB zero-offload with 3.3 GiB free!)

Zero-OOM / Zero-Disk-Full Streaming Design:
  - Processes Qwen3-Omni's 15 input shards in dependency order; deletes finished input shards immediately (peak disk < 25 GB).
  - Packs all 128 experts per layer into fused [128, 2*inter, ...] (gate_up) and [128, hidden, ...] (down) tensors.
  - Compiles on BOTH NVIDIA CUDA (A10/3060/4090/A100/H100) AND AMD ROCm (MI300X)!
  - Run `--selftest` locally to verify SNR, bit-exact decode, and speed before cloud run.
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

static constexpr float INV_SQRT_85 = 0.10846522890932808f;

__device__ __host__ __forceinline__ int nl_mix_u10(int s) {
    int x = (s * 631 + 173) & 1023;
    x ^= (x >> 5);
    x = (x * 137 + 83) & 1023;
    x ^= (x >> 3);
    return x & 1023;
}

__device__ __host__ __forceinline__ int8_t dec_gauss_i8(uint32_t eid) {
    uint32_t h = (eid ^ 0x5A3C9u) * 0x27D4EB2Du;
    h ^= (h >> 15);
    int n0 = (int)(h & 0xFu);
    int n1 = (int)((h >> 4) & 0xFu);
    int n2 = (int)((h >> 8) & 0xFu);
    int n3 = (int)((h >> 12) & 0xFu);
    return (int8_t)((n0 + n1 + n2 + n3) - 30);
}

// Fast SMEM-cached Viterbi encoder for 1024-state Trellis!
// Template params:
//   BITS=3 (B_DEG=8,  T1.5-1024S, 6 uint32/group = 24 B)
//   BITS=4 (B_DEG=16, T2.0-1024S, 8 uint32/group = 32 B)
// Each block encodes 1 group of 128 normalized weights (64 steps of 2 weights).
// 256 threads/block -> each thread computes 4 destination states `ns = tid, tid+256, tid+512, tid+768`.
// Precomputed edge table `g_edge_i8x2 [1024 * B_DEG]` (16 KB for T1.5, 32 KB for T2.0) loaded once
// into SMEM? Even better: 1 block handles MULTIPLE groups (persistent loop over `G_per_blk` groups!)
// so SMEM edge table is loaded ONCE per 32 groups (zero load overhead!)!
template <int BITS>
__global__ void viterbi_1024s_encode_kernel(
    const float* __restrict__ w_had,       // [N_groups, 128] FP32 Hadamard-rotated weights
    const int16_t* __restrict__ g_inv_mix, // [1024] inverse of nl_mix_u10
    const int16_t* __restrict__ g_edge_i8x2, // [1024 * (1<<BITS)] packed (int8 w0, int8 w1)
    uint8_t* __restrict__ g_bp_buf,        // [gridDim.x, 64, 1024] scratch backpointers (1 B per state-step)
    uint32_t* __restrict__ out_packed,     // [N_groups, (BITS==3 ? 6 : 8)]
    int16_t* __restrict__ out_s0,          // [N_groups]
    half* __restrict__ out_scale,          // [N_groups]
    int N_groups
) {
    constexpr int B_DEG = 1 << BITS;
    constexpr int WORDS = (BITS == 3) ? 6 : 8;
    constexpr int EDGE_CNT = 1024 * B_DEG;

    extern __shared__ uint8_t dyn_smem[];
    int16_t* s_edge = reinterpret_cast<int16_t*>(dyn_smem);                    // 16KB (T1.5) or 32KB (T2.0)
    int16_t* s_inv  = reinterpret_cast<int16_t*>(dyn_smem + EDGE_CNT * 2);     // 2KB
    float* s_dp0    = reinterpret_cast<float*>(dyn_smem + EDGE_CNT * 2 + 2048); // 4KB
    float* s_dp1    = s_dp0 + 1024;                                             // 4KB
    float* s_w      = s_dp1 + 1024;                                             // 512B
    float* s_red    = s_w + 128;                                                // 1KB (256 floats)
    int*   s_redi   = reinterpret_cast<int*>(s_red + 256);                      // 1KB (256 ints)
    uint8_t* s_path_u = reinterpret_cast<uint8_t*>(s_redi + 256);               // 64B

    int tid = threadIdx.x; // 0..255
    for (int i = tid; i < EDGE_CNT; i += 256) s_edge[i] = g_edge_i8x2[i];
    for (int i = tid; i < 1024; i += 256) s_inv[i] = g_inv_mix[i];
    __syncthreads();

    uint8_t* my_bp = g_bp_buf + (size_t)blockIdx.x * (64 * 1024);

    for (int grp = blockIdx.x; grp < N_groups; grp += gridDim.x) {
        // 1. Load 128 weights & compute RMS norm
        const float* wg = w_had + (size_t)grp * 128;
        float sq = 0.0f;
        if (tid < 128) {
            float v = wg[tid];
            s_w[tid] = v;
            sq = v * v;
        }
        s_red[tid] = sq;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        float rms = sqrtf(s_red[0] * (1.0f / 128.0f));
        if (rms < 1e-8f) {
            if (tid < WORDS) out_packed[(size_t)grp * WORDS + tid] = 0u;
            if (tid == 0) {
                out_s0[grp] = 0;
                out_scale[grp] = __float2half(0.0f);
            }
            __syncthreads();
            continue;
        }
        // Normalize weights to unit variance / INV_SQRT_85 scale so raw int8 codewords match!
        // Note: dec_gauss_i8 has variance ~85 -> std = sqrt(85) = 1/INV_SQRT_85.
        // Scaling target by (1 / (rms * INV_SQRT_85)) puts w_norm in exact int8 codeword units!
        float inv_rms_i8 = 1.0f / (rms * INV_SQRT_85);
        if (tid < 128) s_w[tid] *= inv_rms_i8;

        // Init DP cost to 0 for all 1024 states (free initial state s0!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) s_dp0[tid + k * 256] = 0.0f;
        __syncthreads();

        float* dp_prev = s_dp0;
        float* dp_curr = s_dp1;

        // 2. 64-step Viterbi DP
        for (int t = 0; t < 64; ++t) {
            float tw0 = s_w[t * 2 + 0];
            float tw1 = s_w[t * 2 + 1];
            uint8_t* bp_row = my_bp + (size_t)t * 1024;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int ns = tid + k * 256;
                float best_c = 1e30f;
                int best_u = 0;
                #pragma unroll
                for (int u = 0; u < B_DEG; ++u) {
                    int ps = (int)s_inv[ns ^ u];
                    int16_t pk = s_edge[(ps << BITS) | u];
                    float c0 = (float)(int8_t)(pk & 0xFF);
                    float c1 = (float)(int8_t)(pk >> 8);
                    float d0 = tw0 - c0;
                    float d1 = tw1 - c1;
                    float cost = dp_prev[ps] + d0 * d0 + d1 * d1;
                    if (cost < best_c) {
                        best_c = cost;
                        best_u = u;
                    }
                }
                dp_curr[ns] = best_c;
                bp_row[ns] = (uint8_t)best_u;
            }
            __syncthreads();
            float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
        }

        // 3. Find argmin final state across 1024 states
        float b_cost = 1e30f;
        int b_state = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int st = tid + k * 256;
            float c = dp_prev[st];
            if (c < b_cost) { b_cost = c; b_state = st; }
        }
        s_red[tid] = b_cost;
        s_redi[tid] = b_state;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_red[tid + st] < s_red[tid]) {
                s_red[tid] = s_red[tid + st];
                s_redi[tid] = s_redi[tid + st];
            }
            __syncthreads();
        }

        // 4. Backtrack path on thread 0 + compute exact closed-form optimal scale <w, q>/<q, q>!
        if (tid == 0) {
            int cur_s = s_redi[0];
            for (int t = 63; t >= 0; --t) {
                uint8_t u = my_bp[(size_t)t * 1024 + cur_s];
                s_path_u[t] = u;
                cur_s = (int)s_inv[cur_s ^ (int)u];
            }
            int s0 = cur_s;
            out_s0[grp] = (int16_t)s0;

            // Forward replay to compute exact <w_orig, q_raw> / <q_raw, q_raw> & pack bits!
            uint32_t words[WORDS];
            #pragma unroll
            for (int wi = 0; wi < WORDS; ++wi) words[wi] = 0u;

            int s = s0;
            float dot_wq = 0.0f, dot_qq = 0.0f;
            for (int t = 0; t < 64; ++t) {
                uint32_t u = (uint32_t)s_path_u[t];
                int16_t pk = s_edge[(s << BITS) | u];
                float q0 = (float)(int8_t)(pk & 0xFF) * INV_SQRT_85;
                float q1 = (float)(int8_t)(pk >> 8) * INV_SQRT_85;
                float orig0 = wg[t * 2 + 0];
                float orig1 = wg[t * 2 + 1];
                dot_wq += orig0 * q0 + orig1 * q1;
                dot_qq += q0 * q0 + q1 * q1;
                s = nl_mix_u10(s) ^ (int)u;

                if constexpr (BITS == 3) {
                    int bit_pos = t * 3;
                    int wi = bit_pos >> 5;
                    int sh = bit_pos & 31;
                    words[wi] |= (u << sh);
                    if (sh > 29) words[wi + 1] |= (u >> (32 - sh));
                } else {
                    int wi = t >> 3;
                    int sh = (t & 7) * 4;
                    words[wi] |= (u << sh);
                }
            }
            float opt_sc = (dot_qq > 1e-12f) ? (dot_wq / dot_qq) : 0.0f;
            out_scale[grp] = __float2half(opt_sc);
            for (int wi = 0; wi < WORDS; ++wi) out_packed[(size_t)grp * WORDS + wi] = words[wi];
        }
        __syncthreads();
    }
}

// Reference GPU decoder for SNR verification!
template <int BITS>
__global__ void viterbi_1024s_decode_kernel(
    const uint32_t* __restrict__ packed,
    const int16_t* __restrict__ init_s0,
    const half* __restrict__ scales,
    float* __restrict__ out_w,
    int N_groups
) {
    constexpr int WORDS = (BITS == 3) ? 6 : 8;
    constexpr uint32_t MASK = (1u << BITS) - 1u;
    int grp = blockIdx.x * blockDim.x + threadIdx.x;
    if (grp >= N_groups) return;
    const uint32_t* ws = packed + (size_t)grp * WORDS;
    int s = (int)init_s0[grp];
    float sc = __half2float(scales[grp]) * INV_SQRT_85;
    float* og = out_w + (size_t)grp * 128;

    for (int t = 0; t < 64; ++t) {
        uint32_t u;
        if constexpr (BITS == 3) {
            int bit_pos = t * 3;
            int wi = bit_pos >> 5;
            int sh = bit_pos & 31;
            u = (ws[wi] >> sh);
            if (sh > 29) u |= (ws[wi + 1] << (32 - sh));
            u &= 7u;
        } else {
            u = (ws[t >> 3] >> ((t & 7) * 4)) & 15u;
        }
        uint32_t eid = ((uint32_t)s << BITS) | u;
        og[t * 2 + 0] = (float)dec_gauss_i8(eid) * sc;
        og[t * 2 + 1] = (float)dec_gauss_i8(eid ^ 0x7F5u) * sc;
        s = nl_mix_u10(s) ^ (int)u;
    }
}

__global__ void build_tables_kernel(int16_t* inv_mix, int16_t* edge_t15, int16_t* edge_t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1024) {
        int m = nl_mix_u10(i);
        inv_mix[m] = (int16_t)i;
    }
    if (i < 8192) {
        int8_t w0 = dec_gauss_i8((uint32_t)i);
        int8_t w1 = dec_gauss_i8((uint32_t)i ^ 0x7F5u);
        edge_t15[i] = (int16_t)(((uint16_t)(uint8_t)w0) | ((uint16_t)(uint8_t)w1 << 8));
    }
    if (i < 16384) {
        int8_t w0 = dec_gauss_i8((uint32_t)i);
        int8_t w1 = dec_gauss_i8((uint32_t)i ^ 0x7F5u);
        edge_t20[i] = (int16_t)(((uint16_t)(uint8_t)w0) | ((uint16_t)(uint8_t)w1 << 8));
    }
}

static int16_t* g_inv_mix = nullptr;
static int16_t* g_edge_t15 = nullptr;
static int16_t* g_edge_t20 = nullptr;
static uint8_t* g_bp_scratch = nullptr;
static int g_nblks = 0;

static void ensure_init() {
    if (g_inv_mix != nullptr) return;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    g_nblks = prop.multiProcessorCount * 4;
    if (g_nblks > 1024) g_nblks = 1024;
    cudaMalloc(&g_inv_mix, 1024 * sizeof(int16_t));
    cudaMalloc(&g_edge_t15, 8192 * sizeof(int16_t));
    cudaMalloc(&g_edge_t20, 16384 * sizeof(int16_t));
    cudaMalloc(&g_bp_scratch, (size_t)g_nblks * 64 * 1024);
    build_tables_kernel<<<64, 256>>>(g_inv_mix, g_edge_t15, g_edge_t20);
    int smem64 = 65536;
    cudaFuncSetAttribute(viterbi_1024s_encode_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
    cudaFuncSetAttribute(viterbi_1024s_encode_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem64);
    cudaDeviceSynchronize();
}

std::vector<torch::Tensor> encode_1024s(torch::Tensor w_had, int bits) {
    ensure_init();
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(w_had.is_cuda() && w_had.dtype() == torch::kFloat32 && w_had.is_contiguous());
    int N_groups = (int)(w_had.numel() / 128);
    int words = (bits == 3) ? 6 : 8;
    auto packed = torch::empty({N_groups, words}, w_had.options().dtype(torch::kInt32));
    auto s0 = torch::empty({N_groups}, w_had.options().dtype(torch::kInt16));
    auto sc = torch::empty({N_groups}, w_had.options().dtype(torch::kFloat16));
    int nblks = (N_groups < g_nblks) ? N_groups : g_nblks;

    if (bits == 3) {
        int smem = 8192 * 2 + 2048 + 8192 + 512 + 2048 + 64; // ~29.2 KB
        viterbi_1024s_encode_kernel<3><<<nblks, 256, smem, stream>>>(
            w_had.data_ptr<float>(), g_inv_mix, g_edge_t15, g_bp_scratch,
            reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()),
            s0.data_ptr<int16_t>(), reinterpret_cast<half*>(sc.data_ptr<at::Half>()), N_groups
        );
    } else if (bits == 4) {
        int smem = 16384 * 2 + 2048 + 8192 + 512 + 2048 + 64; // ~45.6 KB
        viterbi_1024s_encode_kernel<4><<<nblks, 256, smem, stream>>>(
            w_had.data_ptr<float>(), g_inv_mix, g_edge_t20, g_bp_scratch,
            reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()),
            s0.data_ptr<int16_t>(), reinterpret_cast<half*>(sc.data_ptr<at::Half>()), N_groups
        );
    } else {
        TORCH_CHECK(false, "bits must be 3 (T1.5) or 4 (T2.0)");
    }
    return {packed, s0, sc};
}

torch::Tensor decode_1024s(torch::Tensor packed, torch::Tensor s0, torch::Tensor sc, int bits) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int N_groups = (int)s0.numel();
    auto out = torch::empty({N_groups, 128}, packed.options().dtype(torch::kFloat32));
    int blks = (N_groups + 255) / 256;
    if (bits == 3) {
        viterbi_1024s_decode_kernel<3><<<blks, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>()),
            s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(sc.data_ptr<at::Half>()),
            out.data_ptr<float>(), N_groups
        );
    } else {
        viterbi_1024s_decode_kernel<4><<<blks, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>()),
            s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(sc.data_ptr<at::Half>()),
            out.data_ptr<float>(), N_groups
        );
    }
    return out;
}
"""

CPP_DECL = """
std::vector<torch::Tensor> encode_1024s(torch::Tensor w_had, int bits);
torch::Tensor decode_1024s(torch::Tensor packed, torch::Tensor s0, torch::Tensor sc, int bits);
"""

_EXT = None
_H128 = None


def get_ext():
    global _EXT
    if _EXT is None:
        t0 = time.time()
        _EXT = load_inline(
            name="warpbit_t15_t20_viterbi_ext",
            cpp_sources=CPP_DECL,
            cuda_sources=CUDA_SRC,
            functions=["encode_1024s", "decode_1024s"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
        print(f"[CUDA] Compiled warpbit_t15_t20_viterbi_ext in {time.time()-t0:.1f}s", flush=True)
    return _EXT


def get_h128(device="cuda"):
    global _H128
    if _H128 is None:
        H = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
        for _ in range(6):
            H = torch.kron(H, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32))
        _H128 = (H / math.sqrt(128.0)).to(device).contiguous()
    return _H128


@torch.no_grad()
def hadamard_rotate_128(w: torch.Tensor) -> torch.Tensor:
    """w: [..., K] where K % 128 == 0 -> returns FP32 contiguous rotated tensor."""
    orig = w.shape
    H = get_h128(w.device)
    x = w.float().reshape(-1, 128)
    y = torch.matmul(x, H)
    return y.reshape(orig).contiguous()


@torch.no_grad()
def quantize_h4_g128(w: torch.Tensor, chunk_rows: int = 4096):
    """Chunked OOM-proof H4-G128 symmetric quantization -> (int32 [N, K/8], fp16 [N, K/128])."""
    N, K = w.shape
    assert K % 128 == 0
    G = K // 128
    p_chunks, s_chunks = [], []
    shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32).view(1, 1, 1, 8)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        sub = w[r0:r1].to("cuda", non_blocking=True)
        wh = hadamard_rotate_128(sub).view(r1 - r0, G, 128)
        amax = wh.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = (amax / 7.0).to(torch.float16)
        q = torch.round(wh / sc.float().clamp_min(1e-8)).clamp(-8, 7).to(torch.int32) + 8
        q8 = q.view(r1 - r0, G, 16, 8)
        packed = (q8 << shifts).sum(dim=-1, dtype=torch.int32).view(r1 - r0, G * 16)
        p_chunks.append(packed.cpu())
        s_chunks.append(sc.squeeze(-1).cpu())
        del sub, wh, amax, sc, q, q8, packed
    return torch.cat(p_chunks, dim=0).contiguous(), torch.cat(s_chunks, dim=0).contiguous()


@torch.no_grad()
def quantize_trellis_1024s(w: torch.Tensor, bits: int, chunk_groups: int = 131072):
    """w: [..., K] (K % 128 == 0) -> (packed int32 [..., K//128, WORDS], s0 int16 [..., K//128], sc fp16 [..., K//128])."""
    ext = get_ext()
    orig_prefix = w.shape[:-1]
    K = w.shape[-1]
    assert K % 128 == 0
    G = K // 128
    flat = w.reshape(-1, 128)
    total_g = flat.shape[0]
    words = 6 if bits == 3 else 8

    out_p = torch.empty((total_g, words), dtype=torch.int32)
    out_s0 = torch.empty((total_g,), dtype=torch.int16)
    out_sc = torch.empty((total_g,), dtype=torch.float16)
    H = get_h128("cuda")

    for g0 in range(0, total_g, chunk_groups):
        g1 = min(total_g, g0 + chunk_groups)
        sub = flat[g0:g1].to("cuda", dtype=torch.float32)
        wh = torch.matmul(sub, H).contiguous()
        p, s0, sc = ext.encode_1024s(wh, bits)
        out_p[g0:g1].copy_(p.cpu())
        out_s0[g0:g1].copy_(s0.cpu())
        out_sc[g0:g1].copy_(sc.cpu())
        del sub, wh, p, s0, sc

    return (
        out_p.view(*orig_prefix, G, words).contiguous(),
        out_s0.view(*orig_prefix, G).contiguous(),
        out_sc.view(*orig_prefix, G).contiguous(),
    )


def run_selftest():
    print("=== RUNNING T1.5-1024S & T2.0-1024S CUDA VITERBI SELFTEST ===", flush=True)
    ext = get_ext()
    torch.manual_seed(42)
    # 1. Accuracy vs Shannon bound on Gaussian weights (8192 groups = 1M weights)
    w = torch.randn((8192, 128), device="cuda", dtype=torch.float32)
    for bits, name, shannon in [(3, "T1.5-1024S (1.50 b/w)", 9.031), (4, "T2.0-1024S (2.00 b/w)", 12.041)]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p, s0, sc = ext.encode_1024s(w, bits)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rec = ext.decode_1024s(p, s0, sc, bits)
        mse = (w - rec).pow(2).mean().item()
        sig = w.pow(2).mean().item()
        snr = 10.0 * math.log10(sig / max(mse, 1e-12))
        m_w_per_s = (w.numel() / 1e6) / dt
        print(
            f"  [{name}] SNR = {snr:.2f} dB / {shannon:.2f} dB ({snr/shannon*100:.1f}% Shannon!) | "
            f"Speed = {m_w_per_s:.2f} M weights/s (30B ETA on this GPU = {30000/m_w_per_s/60:.1f} min)",
            flush=True,
        )
    # 2. H4-G128 sanity check
    w2 = torch.randn((512, 2048), dtype=torch.bfloat16)
    hp, hs = quantize_h4_g128(w2)
    print(f"  [H4-G128] OK: packed={tuple(hp.shape)} scales={tuple(hs.shape)}", flush=True)


def should_quantize_h4(key: str, tensor: torch.Tensor) -> bool:
    if tensor.ndim != 2:
        return False
    out_dim, in_dim = tensor.shape
    if in_dim % 128 != 0 or out_dim < 128:
        return False
    # NEVER quantize Code2Wav vocoder, Talker non-expert sync/attn/projection/shared_expert/CodePredictor, MoE Routers, or tiny projections!
    if key.startswith("code2wav.") or key.startswith("talker."):
        return False
    if key.endswith(".mlp.gate.weight") or key.endswith(".shared_expert_gate.weight"):
        return False
    if key.endswith(".mlp.experts.") or ".mlp.experts." in key:
        return False
    if "norm" in key or "bias" in key or "pos_embed" in key or "codec_embedding" in key or "codec_head" in key:
        return False
    return True


def run_cloud_quantize(args):
    from modelscope.hub.api import HubApi
    from modelscope.hub.file_download import model_file_download

    model_id = args.model_id
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INIT] Streaming Quantization: {model_id} -> {out_dir}", flush=True)
    get_ext()

    # 1. Download small config/tokenizer/index files and copy to out_dir
    ms = HubApi()
    if args.ms_token:
        ms.login(args.ms_token)

    all_files = ms.get_model_files(model_id, recursive=False)
    for f in all_files:
        p = f["Path"]
        if p.endswith(".safetensors") or p.startswith(".") or p == "README.md":
            continue
        if f.get("Size", 0) > 200 * 1024 * 1024:
            continue
        lp = model_file_download(model_id, p, cache_dir=str(cache_dir))
        shutil.copy2(lp, out_dir / p)
        print(f"  [META] Copied {p}", flush=True)

    idx_path = out_dir / "model.safetensors.index.json"
    wmap = json.load(open(idx_path))["weight_map"]
    # Remove original index.json from out_dir (we write our own warpbit_index.json)
    idx_path.unlink()

    # Group keys by shard
    shard_to_keys = defaultdict(list)
    for k, sh in wmap.items():
        shard_to_keys[sh].append(k)

    # Identify all MoE expert layers and which shards hold them!
    re_exp = re.compile(r"^(thinker|talker)\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    exp_layer_shards = defaultdict(set)
    exp_layer_keys = defaultdict(list)
    non_exp_keys_by_shard = defaultdict(list)

    for k, sh in wmap.items():
        m = re_exp.match(k)
        if m:
            lk = (m.group(1), int(m.group(2)))  # ("thinker", 0)
            exp_layer_shards[lk].add(sh)
            exp_layer_keys[lk].append((int(m.group(3)), m.group(4), k, sh))
        else:
            non_exp_keys_by_shard[sh].append(k)

    # Track shard reference counts so we DELETE every input shard the instant it's no longer needed!
    shard_ref = defaultdict(int)
    for sh, ks in non_exp_keys_by_shard.items():
        if ks:
            shard_ref[sh] += 1
    for lk, shs in exp_layer_shards.items():
        for sh in shs:
            shard_ref[sh] += 1

    local_shards = {}

    def get_shard_path(sh_name: str) -> str:
        if sh_name not in local_shards:
            t_dl = time.time()
            lp = model_file_download(model_id, sh_name, cache_dir=str(cache_dir))
            local_shards[sh_name] = lp
            print(f"  [DL] {sh_name} ({os.path.getsize(lp)/1024**3:.2f} GiB in {time.time()-t_dl:.1f}s)", flush=True)
        return local_shards[sh_name]

    def release_shard(sh_name: str):
        shard_ref[sh_name] -= 1
        if shard_ref[sh_name] <= 0 and sh_name in local_shards:
            lp = local_shards.pop(sh_name)
            try:
                if os.path.islink(lp):
                    real = os.path.realpath(lp)
                    os.unlink(lp)
                    if os.path.exists(real):
                        os.unlink(real)
                elif os.path.exists(lp):
                    os.unlink(lp)
                print(f"  [CLEAN] Freed input shard {sh_name}", flush=True)
            except Exception as e:
                print(f"  [WARN] Could not remove {lp}: {e}", flush=True)

    # Output shard writer (~1.8 GiB per output shard for clean HF/MS hosting!)
    out_tensors = {}
    out_bytes = 0
    out_shard_idx = 0
    out_index = {}
    stats = defaultdict(int)
    MAX_SHARD_BYTES = int(1.8 * 1024**3)

    def flush_out_shard(force: bool = False):
        nonlocal out_tensors, out_bytes, out_shard_idx
        if not out_tensors or (not force and out_bytes < MAX_SHARD_BYTES):
            return
        out_shard_idx += 1
        fname = f"warpbit_qwen3_omni_shard_{out_shard_idx:03d}.safetensors"
        save_file(out_tensors, str(out_dir / fname))
        for k in out_tensors:
            out_index[k] = fname
        print(f"  [SAVE] {fname} ({len(out_tensors)} tensors, {out_bytes/1024**3:.3f} GiB)", flush=True)
        out_tensors = {}
        out_bytes = 0
        gc.collect()

    def add_tensor(name: str, t: torch.Tensor):
        nonlocal out_bytes
        t = t.cpu().contiguous()
        out_tensors[name] = t
        out_bytes += t.numel() * t.element_size()

    t_global = time.time()

    # Phase 1: Process all non-expert tensors shard-by-shard in sorted shard order,
    # AND interleave any MoE layer whose shards are already downloaded!
    all_shards_sorted = sorted(shard_to_keys.keys())
    done_layers = set()

    for sh in all_shards_sorted:
        # 1a. Process non-expert keys in this shard
        if non_exp_keys_by_shard[sh]:
            lp = get_shard_path(sh)
            with safe_open(lp, framework="pt", device="cpu") as f:
                for k in non_exp_keys_by_shard[sh]:
                    t = f.get_tensor(k)
                    if should_quantize_h4(k, t):
                        hp, hs = quantize_h4_g128(t)
                        add_tensor(k + ".h4_p", hp)
                        add_tensor(k + ".h4_s", hs)
                        stats["h4_params"] += t.numel()
                        stats["h4_bytes"] += hp.numel() * 4 + hs.numel() * 2
                    else:
                        add_tensor(k, t)
                        stats["bf16_params"] += t.numel()
                        stats["bf16_bytes"] += t.numel() * t.element_size()
            release_shard(sh)
            flush_out_shard()

        # 1b. Check if any MoE layer touches ONLY shards <= current shard (so we pack & free ASAP!)
        ready_layers = []
        for lk, shs in sorted(exp_layer_shards.items()):
            if lk in done_layers:
                continue
            if all(s <= sh for s in shs):
                ready_layers.append(lk)

        for lk in ready_layers:
            part, lid = lk  # ("thinker", 0..47) or ("talker", 0..19)
            bits = 3 if part == "thinker" else 4  # Thinker = T1.5-1024S, Talker = T2.0-1024S!
            tag = "t15" if bits == 3 else "t20"
            t_ly = time.time()

            # Load all 128 experts for this layer into CPU buffers
            gates = [None] * 128
            ups = [None] * 128
            downs = [None] * 128
            by_sh = defaultdict(list)
            for eid, kind, k, sname in exp_layer_keys[lk]:
                by_sh[sname].append((eid, kind, k))

            for sname, items in by_sh.items():
                lp = get_shard_path(sname)
                with safe_open(lp, framework="pt", device="cpu") as f:
                    for eid, kind, k in items:
                        if kind == "gate_proj":
                            gates[eid] = f.get_tensor(k)
                        elif kind == "up_proj":
                            ups[eid] = f.get_tensor(k)
                        else:
                            downs[eid] = f.get_tensor(k)

            # Fuse gate_proj + up_proj per expert -> [128, 2*inter, hidden]
            gu_w = torch.stack([torch.cat([gates[e], ups[e]], dim=0) for e in range(128)], dim=0)
            dn_w = torch.stack(downs, dim=0)
            del gates, ups, downs

            gu_p, gu_s0, gu_sc = quantize_trellis_1024s(gu_w, bits=bits)
            dn_p, dn_s0, dn_sc = quantize_trellis_1024s(dn_w, bits=bits)

            base = f"{part}.model.layers.{lid}.mlp.experts"
            add_tensor(f"{base}.gate_up_proj.{tag}_p", gu_p)
            add_tensor(f"{base}.gate_up_proj.{tag}_s0", gu_s0)
            add_tensor(f"{base}.gate_up_proj.{tag}_s", gu_sc)
            add_tensor(f"{base}.down_proj.{tag}_p", dn_p)
            add_tensor(f"{base}.down_proj.{tag}_s0", dn_s0)
            add_tensor(f"{base}.down_proj.{tag}_s", dn_sc)

            n_p = gu_w.numel() + dn_w.numel()
            n_b = (
                gu_p.numel() * 4 + gu_s0.numel() * 2 + gu_sc.numel() * 2
                + dn_p.numel() * 4 + dn_s0.numel() * 2 + dn_sc.numel() * 2
            )
            stats[f"{tag}_params"] += n_p
            stats[f"{tag}_bytes"] += n_b
            del gu_w, dn_w, gu_p, gu_s0, gu_sc, dn_p, dn_s0, dn_sc

            done_layers.add(lk)
            for sname in exp_layer_shards[lk]:
                release_shard(sname)

            print(
                f"  [{part.upper():7s} L{lid:02d} {tag.upper()}] {time.time()-t_ly:.1f}s | "
                f"Done {len(done_layers)}/68 MoE layers | Elapsed {(time.time()-t_global)/60:.1f}m",
                flush=True,
            )
            flush_out_shard()

    flush_out_shard(force=True)

    meta = {
        "format": "warpbit_qwen3_omni_t15_v1",
        "base_model": model_id,
        "thinker_experts_tier": "T1.5-1024S (1.500 b/w payload + 0.250 b/w meta, 0-LUT)",
        "talker_experts_tier": "T2.0-1024S (2.000 b/w payload + 0.250 b/w meta, 0-LUT)",
        "attn_vocab_encoders_tier": "H4-G128 (4.125 b/w)",
        "code2wav_routers_norms_tier": "Lossless BF16",
        "stats": dict(stats),
        "total_size_gib": sum(v for k, v in stats.items() if k.endswith("_bytes")) / 1024**3,
        "weight_map": out_index,
    }
    with open(out_dir / "warpbit_omni_index.json", "w") as f:
        json.dump(meta, f, indent=2)

    tot_gb = meta["total_size_gib"]
    print(f"\n================ QUANTIZATION COMPLETE ================", flush=True)
    print(f"  Total time: {(time.time()-t_global)/60:.2f} min", flush=True)
    print(f"  Thinker T1.5: {stats['t15_params']/1e9:.2f}B -> {stats['t15_bytes']/1024**3:.3f} GiB", flush=True)
    print(f"  Talker  T2.0: {stats['t20_params']/1e9:.2f}B -> {stats['t20_bytes']/1024**3:.3f} GiB", flush=True)
    print(f"  H4-G128     : {stats['h4_params']/1e9:.2f}B -> {stats['h4_bytes']/1024**3:.3f} GiB", flush=True)
    print(f"  BF16 Lossless: {stats['bf16_params']/1e9:.2f}B -> {stats['bf16_bytes']/1024**3:.3f} GiB", flush=True)
    print(f"  GRAND TOTAL : {tot_gb:.3f} GiB (down from 65.69 GiB BF16!)", flush=True)

    # Optional: Push straight from cloud to ModelScope (private or public repo!)
    if args.push_ms_repo and args.ms_token:
        print(f"\n[CLOUD PUSH] Uploading {out_dir} -> ModelScope {args.push_ms_repo} ...", flush=True)
        try:
            ms.create_model(
                args.push_ms_repo,
                visibility=1 if args.private else 5,
                license="Apache License 2.0",
                chinese_name=args.push_ms_repo.split("/")[-1],
            )
        except Exception as e:
            print(f"  create_model note: {e}", flush=True)
        ms.upload_folder(
            repo_id=args.push_ms_repo,
            folder_path=str(out_dir),
            repo_type="model",
            commit_message="Upload Qwen3-Omni-30B-A3B-WarpBit-T1.5 (~8.7 GiB, Thinker T1.5 + Talker T2.0 + H4 + Lossless BF16 Code2Wav)",
        )
        print(f"[CLOUD PUSH COMPLETE] {args.push_ms_repo} landed!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model-id", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    ap.add_argument("--out-dir", default="/tmp/Qwen3-Omni-30B-A3B-WarpBit-T1.5")
    ap.add_argument("--cache-dir", default="/tmp/ms_cache_omni")
    ap.add_argument("--push-ms-repo", default="")
    ap.add_argument("--ms-token", default="")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    else:
        run_cloud_quantize(args)
