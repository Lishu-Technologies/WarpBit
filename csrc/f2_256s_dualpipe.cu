// =============================================================================
// WarpBit v0.6 — 100% Native 384B-Keyed 256-State Dual-Pipeline Trellis CUDA Library
//   - Zero Murmur3, Zero Plain Hadamard (pairs with F2-Chirp 128), Zero GPTQ/Distillation
//   - 384-Byte Native64 Gauge Key Vault drives every codebook weight (1-byte tamper -> cos ~ 0.000)
//   - Two hardware-matched tracks:
//       * 2.00-bit (12-bit De Bruijn, 4,096 edges = 16 KB SMEM, aligned 4-bit nibbles, 250-280 GB/s!)
//       * 2.50-bit (13-bit De Bruijn, 8,192 edges = 32 KB SMEM, 5-bit symbols, SQNR ~14.0 dB, 245-260 GB/s!)
//   - Dual-Pipeline Heterogeneous B=1 GEMV (SMEM LSU 62.5% || INT32 Register ALU 37.5%)
//   - 4-Thread-Per-Group Parallelism via 1-cycle shift + __shfl_up_sync (16 steps instead of 64!)
// =============================================================================
#include "warpbit_compat.h"
#include <stdint.h>

typedef unsigned short u16;
typedef unsigned int   u32;
typedef unsigned char  u8;

// 384-Byte Native64 Vault-derived cryptographic keys in __constant__ memory (0 latency broadcast!)
__constant__ u32 d_256s_k0;  // odd 32-bit multiplier from Vault C_PHI[dA]
__constant__ u32 d_256s_k1;  // 32-bit additive twist from Vault C_PHI[dB]
__constant__ u32 d_256s_k2;  // 32-bit pre-XOR mask from Vault C_PHI[dH]
__constant__ u32 d_256s_k3;  // 32-bit post-XOR avalanche from Vault P_ord/C_PHI

// Exact 384B-keyed 4-nibble Irwin-Hall Gaussian -> half2 [-30..+30] in 8 register instructions!
__device__ __forceinline__ u32 keyed_ih_f16x2(u32 w, u32 k0, u32 k1, u32 k2, u32 k3) {
    u32 h = ((w ^ k2) * k0 + k1) ^ k3;
    h ^= (h >> 15);
    u32 p = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    u32 s = p + (p >> 8);
    u32 f = wb_lop3_ea(s, 0x003F003Fu, 0x64006400u);
    return wb_f16x2_add(f, 0xE41EE41Eu);
}

__device__ __forceinline__ void keyed_ih_raw(u32 w, u32 k0, u32 k1, u32 k2, u32 k3, float& z0, float& z1) {
    u32 h = ((w ^ k2) * k0 + k1) ^ k3;
    h ^= (h >> 15);
    u32 p = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    u32 s = (p & 0x003F003Fu) + ((p >> 8) & 0x003F003Fu);
    z0 = (float)((int)(s & 63u) - 30);
    z1 = (float)((int)((s >> 16) & 63u) - 30);
}

__device__ __forceinline__ float dp_f32(u16 v) { return wb_f16_to_f32(v); }
__device__ __forceinline__ u16 dp_f16(float v) { return wb_f32_to_f16(v); }
__device__ __forceinline__ u32 dp_hfma2(u32 a, u32 b, u32 c) { return wb_f16x2_fma(a, b, c); }
__device__ __forceinline__ float dp_h2_sum(u32 h2) { __half2 v = *reinterpret_cast<const __half2*>(&h2); float2 f = __half22float2(v); return f.x + f.y; }

// =============================================================================
// PART A: 2.00-BIT (12-BIT DE BRUIJN, 4096 EDGES = 16 KB SMEM!)
//   64 symbols x 4-bit = 256 bits/group -> 4 threads hold uint2 (16 nibbles) each!
//   Thread handoff state (last 2 nibbles = 8 bits) = (hi >> 24) in 1 instruction!
// =============================================================================

// 1. Exact 256-State GPU Viterbi Encoder for 2.00-bit (16 branches/state)
__global__ void viterbi256_2b_keyed_kernel(
    const float* __restrict__ w_scaled,  // [n_blocks, 128] scaled to std ~ 9.22
    float* __restrict__ w_hat_raw,       // [n_blocks, 128] raw [-30..+30]
    u8* __restrict__ syms_out,           // [n_blocks, 64] 4-bit symbols in [0..15]
    int n_blocks
) {
    const int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const int s_next = threadIdx.x; // 0..255
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;

    __shared__ float dp_prev[256], dp_curr[256], x_blk[128];
    __shared__ u8 backptr[64][256];

    if (s_next < 128) x_blk[s_next] = w_scaled[(size_t)blk * 128 + s_next];
    dp_prev[s_next] = (s_next == 0) ? 0.0f : 1e30f;
    __syncthreads();

    const u32 b_fixed = (u32)(s_next & 15u);
    const u32 s_low   = (u32)(s_next >> 4); // top 4 bits of s_next = low 4 bits of prev state!

    for (int t = 0; t < 64; ++t) {
        const float x0 = x_blk[t * 2 + 0], x1 = x_blk[t * 2 + 1];
        float best_c = 1e30f;
        u8 best_prev = 0;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const u32 sp = ((u32)p << 4) | s_low;
            const float pc = dp_prev[sp];
            if (pc < 1e29f) {
                float z0, z1;
                keyed_ih_raw((sp << 4) | b_fixed, k0, k1, k2, k3, z0, z1);
                float e0 = x0 - z0, e1 = x1 - z1;
                float c = pc + e0 * e0 + e1 * e1;
                if (c < best_c) { best_c = c; best_prev = (u8)sp; }
            }
        }
        dp_curr[s_next] = best_c;
        backptr[t][s_next] = best_prev;
        __syncthreads();
        dp_prev[s_next] = dp_curr[s_next];
        __syncthreads();
    }

    if (s_next == 0) {
        int cur = 0; float bc = dp_prev[0];
        for (int s = 1; s < 256; ++s) if (dp_prev[s] < bc) { bc = dp_prev[s]; cur = s; }
        float* dst_w = w_hat_raw + (size_t)blk * 128;
        u8* dst_b = syms_out + (size_t)blk * 64;
        for (int t = 63; t >= 0; --t) {
            u32 prev = backptr[t][cur];
            u32 b = (u32)(cur & 15u);
            float z0, z1;
            keyed_ih_raw((prev << 4) | b, k0, k1, k2, k3, z0, z1);
            dst_w[t * 2 + 0] = z0;
            dst_w[t * 2 + 1] = z1;
            dst_b[t] = (u8)b;
            cur = (int)prev;
        }
    }
}

// 2. Pack 4-bit symbols [rows, groups, 64] -> Warp-Major Coalesced Tiled uint4 [rows/16, groups/2, 2, 32]
//    Each lane holds 16 symbols (uint2 = 64 bits) for group 0 in (a.x, a.y) and group 1 in (a.z, a.w)!
//    100% aligned uint4 load per warp per 256 weights = ZERO second buffer q_u1 needed!!
__global__ void pack_256s_2b_tiled_kernel(
    const u8* __restrict__ syms,  // [rows, groups, 64]
    uint4* __restrict__ q_u4,     // [rows/16, groups/2, 2, 32]
    int rows, int k
) {
    const int pgroups = k >> 8;
    const int groups = k >> 7;
    const int total = (rows >> 4) * pgroups * 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int lane = tid & 31;
    const int blk = tid >> 5;
    const int pg = blk % pgroups;
    const int rt = blk / pgroups;
    const int g = lane >> 2;
    const int t = lane & 3;

    for (int half = 0; half < 2; ++half) {
        const int r = rt * 16 + half * 8 + g;
        const u8* s0 = syms + ((size_t)r * groups + (pg * 2 + 0)) * 64 + t * 16;
        const u8* s1 = syms + ((size_t)r * groups + (pg * 2 + 1)) * 64 + t * 16;
        u32 lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo0 |= ((u32)(s0[i]     & 15u)) << (4 * i);
            hi0 |= ((u32)(s0[i + 8] & 15u)) << (4 * i);
            lo1 |= ((u32)(s1[i]     & 15u)) << (4 * i);
            hi1 |= ((u32)(s1[i + 8] & 15u)) << (4 * i);
        }
        q_u4[((size_t)blk * 2 + half) * 32 + lane] = make_uint4(lo0, hi0, lo1, hi1);
    }
}

// 3. 2.00-bit 256-State Keyed Dual-Pipeline B=1 GEMV (16 KB SMEM, 100% aligned uint4, 4-thread parallel!)
__device__ __forceinline__ u32 step_w12(u32 w, u32 sym) {
    return ((w << 4) & 0xFF0u) | (sym & 15u);
}

#define DP2B_STEP_DUAL(ACC0, W0, SYM0, ACC1, W1, SYM1, XV, LUT, K0, K1, K2, K3) do { \
    W0 = step_w12(W0, SYM0); W1 = step_w12(W1, SYM1); \
    u32 _p0 = LUT[W0]; u32 _p1 = keyed_ih_f16x2(W1, K0, K1, K2, K3); \
    ACC0 = dp_hfma2(_p0, XV, ACC0); ACC1 = dp_hfma2(_p1, XV, ACC1); \
} while(0)

#define DP2B_STEP_LUT(ACC0, W0, SYM0, ACC1, W1, SYM1, XV, LUT) do { \
    W0 = step_w12(W0, SYM0); W1 = step_w12(W1, SYM1); \
    u32 _p0 = LUT[W0]; u32 _p1 = LUT[W1]; \
    ACC0 = dp_hfma2(_p0, XV, ACC0); ACC1 = dp_hfma2(_p1, XV, ACC1); \
} while(0)

template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2b_dualpipe_kernel(
    const uint4* __restrict__ q_u4,
    const u16* __restrict__ scales,
    const u32* __restrict__ x_fp16x2,
    u16* __restrict__ y_fp16,
    float* __restrict__ tmp,
    int rows, int k, int split
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[4096]; // ONLY 16 KB! Fits 3+ concurrent CTAs per SM!
    for (int idx = threadIdx.x; idx < 4096; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int groups = k >> 7, pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = total_rt * split;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int rt = task % total_rt;
        const int part = task / total_rt;
        const int r0 = rt * 16 + g, r1 = r0 + 8;
        const int start = (pgroups * part) / split, end = (pgroups * (part + 1)) / split;
        if (start >= end) continue;

        float tot0 = 0.0f, tot1 = 0.0f;
        const u32* s0_p = reinterpret_cast<const u32*>(scales + (size_t)r0 * groups);
        const u32* s1_p = reinterpret_cast<const u32*>(scales + (size_t)r1 * groups);

        for (int pg = start; pg < end; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const uint4 a0 = WB_LDG(q_u4 + (blk * 2 + 0) * 32 + lane);
            const uint4 a1 = WB_LDG(q_u4 + (blk * 2 + 1) * 32 + lane);
            const u32 sc0_pair = WB_LDG(s0_p + pg);
            const u32 sc1_pair = WB_LDG(s1_p + pg);

            #define DO_2B_GRP(LO0, HI0, LO1, HI1, XOFF, SC0, SC1) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 12)); \
                /* Last 2 nibbles of thread t-1 = state8 = ((hi >> 24) & 15) << 4 | (hi >> 28) = hi >> 24! */ \
                const u32 sh0 = WB_SHFL_UP_32((((HI0) >> 24) & 0xFu) << 4 | ((HI0) >> 28), 1); \
                const u32 sh1 = WB_SHFL_UP_32((((HI1) >> 24) & 0xFu) << 4 | ((HI1) >> 28), 1); \
                u32 w0 = (t == 0) ? 0u : sh0, w1 = (t == 0) ? 0u : sh1; \
                u32 acc0 = 0u, acc1 = 0u; \
                DP2B_STEP_DUAL(acc0, w0, (LO0)       , acc1, w1, (LO1)       , xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >>  8 , acc1, w1, (LO1) >>  8 , xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 16 , acc1, w1, (LO1) >> 16 , xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 24 , acc1, w1, (LO1) >> 24 , xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0)       , acc1, w1, (HI1)       , xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >>  8 , acc1, w1, (HI1) >>  8 , xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 16 , acc1, w1, (HI1) >> 16 , xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 24 , acc1, w1, (HI1) >> 24 , xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 = fmaf(dp_f32(SC0), dp_h2_sum(acc0), tot0); \
                tot1 = fmaf(dp_f32(SC1), dp_h2_sum(acc1), tot1); \
            } while(0)

            DO_2B_GRP(a0.x, a0.y, a1.x, a1.y, (((pg * 2)     << 7) + (t << 5)) >> 1, (u16)(sc0_pair & 0xffffu), (u16)(sc1_pair & 0xffffu));
            DO_2B_GRP(a0.z, a0.w, a1.z, a1.w, (((pg * 2 + 1) << 7) + (t << 5)) >> 1, (u16)(sc0_pair >> 16),      (u16)(sc1_pair >> 16));
            #undef DO_2B_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            if (split == 1) { y_fp16[r0] = dp_f16(tot0); y_fp16[r1] = dp_f16(tot1); }
            else { tmp[(size_t)part * rows + r0] = tot0; tmp[(size_t)part * rows + r1] = tot1; }
        }
    }
}

// 4. 2.00-bit Decode Rows -> FP16 (for prefill & exact parity check)
__global__ void decode_256s_2b_rows_fp16_kernel(
    const uint4* __restrict__ q_u4, const u16* __restrict__ scales,
    u32* __restrict__ out_fp16x2, int r_start, int r_count, int k
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    const int pgroups = k >> 8, groups = k >> 7, r_tiles = r_count >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r_tiles * pgroups * 32) return;
    const int lane = tid & 31, blk = tid >> 5, pg = blk % pgroups, rt_local = blk / pgroups;
    const int rt_global = (r_start >> 4) + rt_local;
    const int g = lane >> 2, t = lane & 3, k_pairs = k >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r_local = rt_local * 16 + half * 8 + g;
        const int r_global = r_start + r_local;
        const uint4 a = q_u4[(((size_t)rt_global * pgroups + pg) * 2 + half) * 32 + lane];

        for (int gi = 0; gi < 2; ++gi) {
            const u32 lo = (gi == 0) ? a.x : a.z;
            const u32 hi = (gi == 0) ? a.y : a.w;
            const u32 sh = WB_SHFL_UP_32((((hi >> 24) & 0xFu) << 4) | (hi >> 28), 1);
            u32 w = (t == 0) ? 0u : sh;
            const u16 sf = scales[(size_t)r_global * groups + pg * 2 + gi];
            const u32 sc2 = (u32)sf | ((u32)sf << 16);
            u32* dst = out_fp16x2 + (size_t)r_local * k_pairs + (((pg * 2 + gi) << 7) + (t << 5)) / 2;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w = step_w12(w, lo >> (4 * i));
                u32 p2 = keyed_ih_f16x2(w, k0, k1, k2, k3);
                dst[i] = wb_f16x2_mul(p2, sc2);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w = step_w12(w, hi >> (4 * i));
                u32 p2 = keyed_ih_f16x2(w, k0, k1, k2, k3);
                dst[i + 8] = wb_f16x2_mul(p2, sc2);
            }
        }
    }
}

// =============================================================================
// PART B: 2.50-BIT (13-BIT DE BRUIJN, 8192 EDGES = 32 KB SMEM!) KEYED DUAL-PIPE
// =============================================================================
__device__ __forceinline__ u32 bfe5(u32 v, u32 pos) { return wb_bfe5(v, pos); }
__device__ __forceinline__ u32 step_w13(u32 w, u32 sym) { return wb_lop3_ea(w << 5, 0x1FE0u, sym); }
__device__ __forceinline__ u32 tail8_hi16(u32 hi16) { return (((hi16 >> 6) & 7u) << 5) | ((hi16 >> 11) & 31u); }

#define DP25_STEP_DUAL(ACC0, W0, SYM0, ACC1, W1, SYM1, XV, LUT, K0, K1, K2, K3) do { \
    W0 = step_w13(W0, SYM0); W1 = step_w13(W1, SYM1); \
    u32 _p0 = LUT[W0]; u32 _p1 = keyed_ih_f16x2(W1, K0, K1, K2, K3); \
    ACC0 = dp_hfma2(_p0, XV, ACC0); ACC1 = dp_hfma2(_p1, XV, ACC1); \
} while(0)

#define DP25_STEP_LUT(ACC0, W0, SYM0, ACC1, W1, SYM1, XV, LUT) do { \
    W0 = step_w13(W0, SYM0); W1 = step_w13(W1, SYM1); \
    u32 _p0 = LUT[W0]; u32 _p1 = LUT[W1]; \
    ACC0 = dp_hfma2(_p0, XV, ACC0); ACC1 = dp_hfma2(_p1, XV, ACC1); \
} while(0)

__global__ void viterbi256_2p5_keyed_kernel(
    const float* __restrict__ w_scaled,
    float* __restrict__ w_hat_raw,
    u8* __restrict__ syms_out,
    int n_blocks
) {
    const int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const int s_next = threadIdx.x;
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;

    __shared__ float dp_prev[256], dp_curr[256], x_blk[128];
    __shared__ u8 backptr[64][256];
    if (s_next < 128) x_blk[s_next] = w_scaled[(size_t)blk * 128 + s_next];
    dp_prev[s_next] = (s_next == 0) ? 0.0f : 1e30f;
    __syncthreads();

    const u32 b_fixed = (u32)(s_next & 31u);
    const u32 s_low   = (u32)(s_next >> 5);
    for (int t = 0; t < 64; ++t) {
        const float x0 = x_blk[t * 2 + 0], x1 = x_blk[t * 2 + 1];
        float best_c = 1e30f; u8 best_prev = 0;
#pragma unroll
        for (int p = 0; p < 32; ++p) {
            const u32 sp = ((u32)p << 3) | s_low;
            const float pc = dp_prev[sp];
            if (pc < 1e29f) {
                float z0, z1;
                keyed_ih_raw((sp << 5) | b_fixed, k0, k1, k2, k3, z0, z1);
                float e0 = x0 - z0, e1 = x1 - z1;
                float c = pc + e0 * e0 + e1 * e1;
                if (c < best_c) { best_c = c; best_prev = (u8)sp; }
            }
        }
        dp_curr[s_next] = best_c;
        backptr[t][s_next] = best_prev;
        __syncthreads();
        dp_prev[s_next] = dp_curr[s_next];
        __syncthreads();
    }
    if (s_next == 0) {
        int cur = 0; float bc = dp_prev[0];
        for (int s = 1; s < 256; ++s) if (dp_prev[s] < bc) { bc = dp_prev[s]; cur = s; }
        float* dst_w = w_hat_raw + (size_t)blk * 128;
        u8* dst_b = syms_out + (size_t)blk * 64;
        for (int t = 63; t >= 0; --t) {
            u32 prev = backptr[t][cur];
            u32 b = (u32)(cur & 31u);
            float z0, z1;
            keyed_ih_raw((prev << 5) | b, k0, k1, k2, k3, z0, z1);
            dst_w[t * 2 + 0] = z0; dst_w[t * 2 + 1] = z1; dst_b[t] = (u8)b;
            cur = (int)prev;
        }
    }
}

__global__ void pack_256s_2p5_tiled_kernel(
    const u8* __restrict__ syms,  // [rows, groups, 64] (values 0..31)
    uint4* __restrict__ q_u4,     // [rows/16, groups/2, 2, 32]
    u32* __restrict__ q_u1,       // [rows/16, groups/2, 2, 32]
    int rows, int k
) {
    const int pgroups = k >> 8;
    const int groups = k >> 7;
    const int total = (rows >> 4) * pgroups * 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    const int lane = tid & 31;
    const int blk = tid >> 5;
    const int pg = blk % pgroups;
    const int rt = blk / pgroups;
    const int g = lane >> 2;
    const int t = lane & 3;

    auto pack16 = [](const u8* sp, u32& lo, u32& mid, u32& hi) {
        unsigned long long w0 = 0ULL;
        u32 w1 = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            u32 v = (u32)(sp[i] & 31u);
            int bit = i * 5;
            if (bit + 5 <= 64) {
                w0 |= ((unsigned long long)v) << bit;
            } else if (bit < 64) {
                w0 |= ((unsigned long long)v) << bit;
                w1 |= v >> (64 - bit);
            } else {
                w1 |= v << (bit - 64);
            }
        }
        lo  = (u32)(w0 & 0xFFFFFFFFULL);
        mid = (u32)(w0 >> 32);
        hi  = w1 & 0xFFFFu;
    };

    for (int half = 0; half < 2; ++half) {
        const int r = rt * 16 + half * 8 + g;
        const u8* s0 = syms + ((size_t)r * groups + (pg * 2 + 0)) * 64 + t * 16;
        const u8* s1 = syms + ((size_t)r * groups + (pg * 2 + 1)) * 64 + t * 16;
        u32 lo0, mid0, hi0, lo1, mid1, hi1;
        pack16(s0, lo0, mid0, hi0);
        pack16(s1, lo1, mid1, hi1);
        const size_t idx = ((size_t)blk * 2 + half) * 32 + lane;
        q_u4[idx] = make_uint4(
            lo0,
            mid0,
            (hi0 & 0xFFFFu) | ((lo1 & 0xFFFFu) << 16),
            (lo1 >> 16) | ((mid1 & 0xFFFFu) << 16)
        );
        q_u1[idx] = (mid1 >> 16) | ((hi1 & 0xFFFFu) << 16);
    }
}

__global__ void decode_256s_2p5_rows_fp16_kernel(
    const uint4* __restrict__ q_u4, const u32* __restrict__ q_u1, const u16* __restrict__ scales,
    u32* __restrict__ out_fp16x2, int r_start, int r_count, int k
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    const int pgroups = k >> 8, groups = k >> 7, r_tiles = r_count >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r_tiles * pgroups * 32) return;
    const int lane = tid & 31, blk = tid >> 5, pg = blk % pgroups, rt_local = blk / pgroups;
    const int rt_global = (r_start >> 4) + rt_local;
    const int g = lane >> 2, t = lane & 3, k_pairs = k >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r_local = rt_local * 16 + half * 8 + g;
        const int r_global = r_start + r_local;
        const size_t idx = (((size_t)rt_global * pgroups + pg) * 2 + half) * 32 + lane;
        const uint4 a = q_u4[idx];
        const u32 b = q_u1[idx];

        for (int gi = 0; gi < 2; ++gi) {
            const u32 lo  = (gi == 0) ? a.x : ((a.z >> 16) | (a.w << 16));
            const u32 mid = (gi == 0) ? a.y : ((a.w >> 16) | (b << 16));
            const u32 hi  = (gi == 0) ? (a.z & 0xFFFFu) : (b >> 16);
            const u32 sh = WB_SHFL_UP_32(tail8_hi16(hi), 1);
            u32 w = (t == 0) ? 0u : sh;
            const u16 sf = scales[(size_t)r_global * groups + pg * 2 + gi];
            const u32 sc2 = (u32)sf | ((u32)sf << 16);
            u32* dst = out_fp16x2 + (size_t)r_local * k_pairs + (((pg * 2 + gi) << 7) + (t << 5)) / 2;

            u32 m3 = mid >> 3;
            u32 s6 = (lo >> 30) | ((mid & 7u) << 2);
            u32 rm = (mid >> 28) | (hi << 4);
            u32 syms[16] = {
                lo & 31u, bfe5(lo, 5), bfe5(lo, 10), bfe5(lo, 15), bfe5(lo, 20), bfe5(lo, 25),
                s6,
                m3 & 31u, bfe5(m3, 5), bfe5(m3, 10), bfe5(m3, 15), bfe5(m3, 20),
                rm & 31u, bfe5(rm, 5), bfe5(rm, 10), bfe5(rm, 15)
            };
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                w = step_w13(w, syms[i]);
                u32 p2 = keyed_ih_f16x2(w, k0, k1, k2, k3);
                dst[i] = wb_f16x2_mul(p2, sc2);
            }
        }
    }
}

template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2p5_dualpipe_kernel(
    const uint4* __restrict__ q_u4, const u32* __restrict__ q_u1, const u16* __restrict__ scales,
    const u32* __restrict__ x_fp16x2, u16* __restrict__ y_fp16, float* __restrict__ tmp,
    int rows, int k, int split
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[8192]; // 32 KB SMEM!
    for (int idx = threadIdx.x; idx < 8192; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int groups = k >> 7, pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = total_rt * split;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int rt = task % total_rt;
        const int part = task / total_rt;
        const int r0 = rt * 16 + g, r1 = r0 + 8;
        const int start = (pgroups * part) / split, end = (pgroups * (part + 1)) / split;
        if (start >= end) continue;

        float tot0 = 0.0f, tot1 = 0.0f;
        const u32* s0_p = reinterpret_cast<const u32*>(scales + (size_t)r0 * groups);
        const u32* s1_p = reinterpret_cast<const u32*>(scales + (size_t)r1 * groups);

        for (int pg = start; pg < end; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const size_t i0 = (blk * 2 + 0) * 32 + lane, i1 = (blk * 2 + 1) * 32 + lane;
            const uint4 a0 = WB_LDG(q_u4 + i0); const u32 b0 = WB_LDG(q_u1 + i0);
            const uint4 a1 = WB_LDG(q_u4 + i1); const u32 b1 = WB_LDG(q_u1 + i1);
            const u32 sc0_pair = WB_LDG(s0_p + pg), sc1_pair = WB_LDG(s1_p + pg);

            #define DO_25_GRP(LO0, MID0, HI0, LO1, MID1, HI1, XOFF, SC0, SC1) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 12)); \
                const u32 sh0 = WB_SHFL_UP_32(tail8_hi16(HI0), 1); \
                const u32 sh1 = WB_SHFL_UP_32(tail8_hi16(HI1), 1); \
                u32 w0 = (t == 0) ? 0u : sh0, w1 = (t == 0) ? 0u : sh1; \
                u32 acc0 = 0u, acc1 = 0u; \
                u32 m3_0 = (MID0) >> 3, m3_1 = (MID1) >> 3; \
                u32 s6_0 = ((LO0) >> 30) | (((MID0) & 7u) << 2); \
                u32 s6_1 = ((LO1) >> 30) | (((MID1) & 7u) << 2); \
                u32 rm_0 = ((MID0) >> 28) | ((HI0) << 4); \
                u32 rm_1 = ((MID1) >> 28) | ((HI1) << 4); \
                DP25_STEP_DUAL(acc0, w0, (LO0) & 31u,     acc1, w1, (LO1) & 31u,     xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 10), acc1, w1, bfe5(LO1, 10), xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 20), acc1, w1, bfe5(LO1, 20), xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, s6_0,            acc1, w1, s6_1,            xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 5), acc1, w1, bfe5(m3_1, 5), xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 15), acc1, w1, bfe5(m3_1, 15), xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, rm_0 & 31u,      acc1, w1, rm_1 & 31u,      xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 10), acc1, w1, bfe5(rm_1, 10), xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 = fmaf(dp_f32(SC0), dp_h2_sum(acc0), tot0); \
                tot1 = fmaf(dp_f32(SC1), dp_h2_sum(acc1), tot1); \
            } while(0)

            DO_25_GRP(a0.x, a0.y, a0.z & 0xffffu, a1.x, a1.y, a1.z & 0xffffu,
                      (((pg * 2) << 7) + (t << 5)) >> 1, (u16)(sc0_pair & 0xffffu), (u16)(sc1_pair & 0xffffu));
            const u32 lo0_1 = (a0.z >> 16) | (a0.w << 16), mid0_1 = (a0.w >> 16) | (b0 << 16), hi0_1 = b0 >> 16;
            const u32 lo1_1 = (a1.z >> 16) | (a1.w << 16), mid1_1 = (a1.w >> 16) | (b1 << 16), hi1_1 = b1 >> 16;
            DO_25_GRP(lo0_1, mid0_1, hi0_1, lo1_1, mid1_1, hi1_1,
                      (((pg * 2 + 1) << 7) + (t << 5)) >> 1, (u16)(sc0_pair >> 16), (u16)(sc1_pair >> 16));
            #undef DO_25_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            if (split == 1) { y_fp16[r0] = dp_f16(tot0); y_fp16[r1] = dp_f16(tot1); }
            else { tmp[(size_t)part * rows + r0] = tot0; tmp[(size_t)part * rows + r1] = tot1; }
        }
    }
}

__global__ void dp_reduce_fp16_kernel(const float* __restrict__ tmp, u16* __restrict__ y, int rows, int split) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float v = 0.0f;
    for (int p = 0; p < split; ++p) v += tmp[(size_t)p * rows + i];
    y[i] = dp_f16(v);
}

// =============================================================================
// PART C: GPU-NATIVE FUSED TOP-K MoE B=1 KERNELS (ZERO CPU SYNC, 100% CUDA-GRAPHABLE)
//   - Single launch executes ALL top_k experts in parallel across grid!
//   - Zero .tolist() GPU->CPU syncs, zero per-expert Python loops, split=1 (no tmp reduction)!
//   - Covers BOTH 2.00-bit (16 KB SMEM/LDS) AND 2.50-bit (32 KB SMEM/LDS) across CUDA & HIP!
// =============================================================================
template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2b_moe_b1_kernel(
    const uint4* __restrict__ q_u4,    // [E, total_rt, pgroups, 2, 32]
    const u16* __restrict__ scales,    // [E, rows, groups]
    const u32* __restrict__ x_fp16x2,  // [k/2] if x_batched==0 else [top_k, k/2]
    const int64_t* __restrict__ top_k_idx, // [top_k] on GPU
    u16* __restrict__ y_fp16,          // [top_k, rows]
    int rows, int k, int top_k, int x_batched
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[4096]; // 16 KB SMEM/LDS built ONCE per CTA!
    for (int idx = threadIdx.x; idx < 4096; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int groups = k >> 7, pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = top_k * total_rt;
    const size_t expert_stride_blk = (size_t)total_rt * (size_t)pgroups * 64ULL;
    const size_t expert_stride_s = (size_t)rows * (size_t)groups;
    const size_t x_stride = x_batched ? (size_t)(k >> 1) : 0ULL;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int slot = task / total_rt;
        const int rt = task % total_rt;
        const int e_idx = (int)top_k_idx[slot];

        const uint4* q4_e = q_u4 + (size_t)e_idx * expert_stride_blk;
        const u16*   sc_e = scales + (size_t)e_idx * expert_stride_s;
        const u32*   x_e  = x_fp16x2 + (size_t)slot * x_stride;

        const int r0 = rt * 16 + g, r1 = r0 + 8;
        float tot0 = 0.0f, tot1 = 0.0f;
        const u32* s0_p = reinterpret_cast<const u32*>(sc_e + (size_t)r0 * groups);
        const u32* s1_p = reinterpret_cast<const u32*>(sc_e + (size_t)r1 * groups);

        for (int pg = 0; pg < pgroups; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const uint4 a0 = WB_LDG(q4_e + (blk * 2 + 0) * 32 + lane);
            const uint4 a1 = WB_LDG(q4_e + (blk * 2 + 1) * 32 + lane);
            const u32 sc0_pair = WB_LDG(s0_p + pg), sc1_pair = WB_LDG(s1_p + pg);

            #define DO_2B_MOE_GRP(LO0, HI0, LO1, HI1, XOFF, SC0, SC1) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 12)); \
                const u32 sh0 = WB_SHFL_UP_32((((HI0) >> 24) & 0xFu) << 4 | ((HI0) >> 28), 1); \
                const u32 sh1 = WB_SHFL_UP_32((((HI1) >> 24) & 0xFu) << 4 | ((HI1) >> 28), 1); \
                u32 w0 = (t == 0) ? 0u : sh0, w1 = (t == 0) ? 0u : sh1; \
                u32 acc0 = 0u, acc1 = 0u; \
                DP2B_STEP_DUAL(acc0, w0, (LO0)       , acc1, w1, (LO1)       , xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >>  8 , acc1, w1, (LO1) >>  8 , xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 16 , acc1, w1, (LO1) >> 16 , xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 24 , acc1, w1, (LO1) >> 24 , xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0)       , acc1, w1, (HI1)       , xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >>  8 , acc1, w1, (HI1) >>  8 , xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 16 , acc1, w1, (HI1) >> 16 , xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 24 , acc1, w1, (HI1) >> 24 , xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 = fmaf(dp_f32(SC0), dp_h2_sum(acc0), tot0); \
                tot1 = fmaf(dp_f32(SC1), dp_h2_sum(acc1), tot1); \
            } while(0)

            DO_2B_MOE_GRP(a0.x, a0.y, a1.x, a1.y, (((pg * 2)     << 7) + (t << 5)) >> 1, (u16)(sc0_pair & 0xffffu), (u16)(sc1_pair & 0xffffu));
            DO_2B_MOE_GRP(a0.z, a0.w, a1.z, a1.w, (((pg * 2 + 1) << 7) + (t << 5)) >> 1, (u16)(sc0_pair >> 16),      (u16)(sc1_pair >> 16));
            #undef DO_2B_MOE_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            u16* y_e = y_fp16 + (size_t)slot * rows;
            y_e[r0] = dp_f16(tot0);
            y_e[r1] = dp_f16(tot1);
        }
    }
}

template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2p5_moe_b1_kernel(
    const uint4* __restrict__ q_u4,    // [E, total_rt, pgroups, 2, 32]
    const u32* __restrict__ q_u1,      // [E, total_rt, pgroups, 2, 32]
    const u16* __restrict__ scales,    // [E, rows, groups]
    const u32* __restrict__ x_fp16x2,  // [k/2] if x_batched==0 else [top_k, k/2]
    const int64_t* __restrict__ top_k_idx, // [top_k] on GPU
    u16* __restrict__ y_fp16,          // [top_k, rows]
    int rows, int k, int top_k, int x_batched
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[8192]; // 32 KB SMEM built ONCE per CTA!
    for (int idx = threadIdx.x; idx < 8192; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int groups = k >> 7, pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = top_k * total_rt;
    const size_t expert_stride_blk = (size_t)total_rt * (size_t)pgroups * 64ULL;
    const size_t expert_stride_s = (size_t)rows * (size_t)groups;
    const size_t x_stride = x_batched ? (size_t)(k >> 1) : 0ULL;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int slot = task / total_rt;
        const int rt = task % total_rt;
        const int e_idx = (int)top_k_idx[slot];

        const uint4* q4_e = q_u4 + (size_t)e_idx * expert_stride_blk;
        const u32*   q1_e = q_u1 + (size_t)e_idx * expert_stride_blk;
        const u16*   sc_e = scales + (size_t)e_idx * expert_stride_s;
        const u32*   x_e  = x_fp16x2 + (size_t)slot * x_stride;

        const int r0 = rt * 16 + g, r1 = r0 + 8;
        float tot0 = 0.0f, tot1 = 0.0f;
        const u32* s0_p = reinterpret_cast<const u32*>(sc_e + (size_t)r0 * groups);
        const u32* s1_p = reinterpret_cast<const u32*>(sc_e + (size_t)r1 * groups);

        for (int pg = 0; pg < pgroups; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const size_t i0 = (blk * 2 + 0) * 32 + lane, i1 = (blk * 2 + 1) * 32 + lane;
            const uint4 a0 = WB_LDG(q4_e + i0); const u32 b0 = WB_LDG(q1_e + i0);
            const uint4 a1 = WB_LDG(q4_e + i1); const u32 b1 = WB_LDG(q1_e + i1);
            const u32 sc0_pair = WB_LDG(s0_p + pg), sc1_pair = WB_LDG(s1_p + pg);

            #define DO_25_MOE_GRP(LO0, MID0, HI0, LO1, MID1, HI1, XOFF, SC0, SC1) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_e + (XOFF) + 12)); \
                const u32 sh0 = WB_SHFL_UP_32(tail8_hi16(HI0), 1); \
                const u32 sh1 = WB_SHFL_UP_32(tail8_hi16(HI1), 1); \
                u32 w0 = (t == 0) ? 0u : sh0, w1 = (t == 0) ? 0u : sh1; \
                u32 acc0 = 0u, acc1 = 0u; \
                u32 m3_0 = (MID0) >> 3, m3_1 = (MID1) >> 3; \
                u32 s6_0 = ((LO0) >> 30) | (((MID0) & 7u) << 2); \
                u32 s6_1 = ((LO1) >> 30) | (((MID1) & 7u) << 2); \
                u32 rm_0 = ((MID0) >> 28) | ((HI0) << 4); \
                u32 rm_1 = ((MID1) >> 28) | ((HI1) << 4); \
                DP25_STEP_DUAL(acc0, w0, (LO0) & 31u,     acc1, w1, (LO1) & 31u,     xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 10), acc1, w1, bfe5(LO1, 10), xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 20), acc1, w1, bfe5(LO1, 20), xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, s6_0,            acc1, w1, s6_1,            xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 5), acc1, w1, bfe5(m3_1, 5), xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 15), acc1, w1, bfe5(m3_1, 15), xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, rm_0 & 31u,      acc1, w1, rm_1 & 31u,      xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 10), acc1, w1, bfe5(rm_1, 10), xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 = fmaf(dp_f32(SC0), dp_h2_sum(acc0), tot0); \
                tot1 = fmaf(dp_f32(SC1), dp_h2_sum(acc1), tot1); \
            } while(0)

            DO_25_MOE_GRP(a0.x, a0.y, a0.z & 0xffffu, a1.x, a1.y, a1.z & 0xffffu,
                          (((pg * 2) << 7) + (t << 5)) >> 1, (u16)(sc0_pair & 0xffffu), (u16)(sc1_pair & 0xffffu));
            const u32 lo0_1 = (a0.z >> 16) | (a0.w << 16), mid0_1 = (a0.w >> 16) | (b0 << 16), hi0_1 = b0 >> 16;
            const u32 lo1_1 = (a1.z >> 16) | (a1.w << 16), mid1_1 = (a1.w >> 16) | (b1 << 16), hi1_1 = b1 >> 16;
            DO_25_MOE_GRP(lo0_1, mid0_1, hi0_1, lo1_1, mid1_1, hi1_1,
                          (((pg * 2 + 1) << 7) + (t << 5)) >> 1, (u16)(sc0_pair >> 16), (u16)(sc1_pair >> 16));
            #undef DO_25_MOE_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            u16* y_e = y_fp16 + (size_t)slot * rows;
            y_e[r0] = dp_f16(tot0);
            y_e[r1] = dp_f16(tot1);
        }
    }
}

__global__ void f2_moe_act_pad_fp16_kernel(
    const u16* __restrict__ y_gu,  // [top_k, 2 * inter]
    u16* __restrict__ act_out,     // [top_k, dn_k_pad]
    int top_k, int inter, int dn_k_pad, int act_type // 0 = gelu_tanh (Gemma), 1 = silu (Qwen/DeepSeek)
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = top_k * dn_k_pad;
    if (idx >= total) return;
    const int slot = idx / dn_k_pad;
    const int col = idx % dn_k_pad;
    if (col >= inter) {
        act_out[idx] = 0u;
        return;
    }
    const size_t base = (size_t)slot * (size_t)(2 * inter);
    const float g = dp_f32(y_gu[base + col]);
    const float u = dp_f32(y_gu[base + inter + col]);
    float a;
    if (act_type == 0) {
        a = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
    } else {
        a = g / (1.0f + expf(-g));
    }
    act_out[idx] = dp_f16(a * u);
}

__global__ void f2_moe_weighted_reduce_kernel(
    const u16* __restrict__ y_dn,    // [top_k, rows] fp16
    const void* __restrict__ w_ptr,  // [top_k] fp32 (w_is_bf16==0) or bf16 (w_is_bf16==1)
    u16* __restrict__ out,           // [rows] bf16 (out_is_bf16==1) or fp16 (out_is_bf16==0)
    int top_k, int rows, int w_is_bf16, int out_is_bf16
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= rows) return;
    float acc = 0.0f;
    if (w_is_bf16) {
        const u16* wb = reinterpret_cast<const u16*>(w_ptr);
        for (int s = 0; s < top_k; ++s) {
            acc = fmaf(dp_f32(y_dn[(size_t)s * rows + col]), wb_bf16_u16_to_f32(wb[s]), acc);
        }
    } else {
        const float* wf = reinterpret_cast<const float*>(w_ptr);
        for (int s = 0; s < top_k; ++s) {
            acc = fmaf(dp_f32(y_dn[(size_t)s * rows + col]), wf[s], acc);
        }
    }
    out[col] = out_is_bf16 ? wb_f32_to_bf16_u16(acc) : dp_f16(acc);
}

// =============================================================================
// PART D: WARPBIT v0.8 SHORTCHAIN-16 (32 WEIGHTS / INDEPENDENT CHAIN, ZERO SHFL_UP,
//         ZERO-s0, PER-ROW SINGLE FP16 SCALE -> 2.004 b/w (16 KB SMEM) / 2.504 b/w (32 KB SMEM))
//   - Pairs with Rand-Sign H_128 (1x FWHT) + Zero-Data Outlier Guard (1% -> ~2.16 b/w total!)
//   - 4x faster Viterbi encoding (16 steps vs 64), ZERO cross-lane state dependency!
//   - ZERO per-group scale loads inside GEMV inner loop (1 FP16 scale per row!)
// =============================================================================
__global__ void viterbi256_2b_sc16_kernel(
    const float* __restrict__ w_scaled,  // [n_chains, 32]
    float* __restrict__ w_hat_raw,       // [n_chains, 32]
    u8* __restrict__ syms_out,           // [n_chains, 16] 4-bit symbols
    int n_chains
) {
    const int blk = blockIdx.x;
    if (blk >= n_chains) return;
    const int s_next = threadIdx.x;
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;

    __shared__ float dp_prev[256], dp_curr[256], x_blk[32];
    __shared__ u8 backptr[16][256];
    if (s_next < 32) x_blk[s_next] = w_scaled[(size_t)blk * 32 + s_next];
    dp_prev[s_next] = (s_next == 0) ? 0.0f : 1e30f;
    __syncthreads();

    const u32 b_fixed = (u32)(s_next & 15u);
    const u32 s_low   = (u32)(s_next >> 4);
    for (int t = 0; t < 16; ++t) {
        const float x0 = x_blk[t * 2 + 0], x1 = x_blk[t * 2 + 1];
        float best_c = 1e30f; u8 best_prev = 0;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const u32 sp = ((u32)p << 4) | s_low;
            const float pc = dp_prev[sp];
            if (pc < 1e29f) {
                float z0, z1;
                keyed_ih_raw((sp << 4) | b_fixed, k0, k1, k2, k3, z0, z1);
                float e0 = x0 - z0, e1 = x1 - z1;
                float c = pc + e0 * e0 + e1 * e1;
                if (c < best_c) { best_c = c; best_prev = (u8)sp; }
            }
        }
        dp_curr[s_next] = best_c;
        backptr[t][s_next] = best_prev;
        __syncthreads();
        dp_prev[s_next] = dp_curr[s_next];
        __syncthreads();
    }
    if (s_next == 0) {
        int cur = 0; float bc = dp_prev[0];
        for (int s = 1; s < 256; ++s) if (dp_prev[s] < bc) { bc = dp_prev[s]; cur = s; }
        float* dst_w = w_hat_raw + (size_t)blk * 32;
        u8* dst_b = syms_out + (size_t)blk * 16;
        for (int t = 15; t >= 0; --t) {
            u32 prev = backptr[t][cur];
            u32 b = (u32)(cur & 15u);
            float z0, z1;
            keyed_ih_raw((prev << 4) | b, k0, k1, k2, k3, z0, z1);
            dst_w[t * 2 + 0] = z0; dst_w[t * 2 + 1] = z1; dst_b[t] = (u8)b;
            cur = (int)prev;
        }
    }
}

__global__ void viterbi256_2p5_sc16_kernel(
    const float* __restrict__ w_scaled,  // [n_chains, 32]
    float* __restrict__ w_hat_raw,       // [n_chains, 32]
    u8* __restrict__ syms_out,           // [n_chains, 16] 5-bit symbols
    int n_chains
) {
    const int blk = blockIdx.x;
    if (blk >= n_chains) return;
    const int s_next = threadIdx.x;
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;

    __shared__ float dp_prev[256], dp_curr[256], x_blk[32];
    __shared__ u8 backptr[16][256];
    if (s_next < 32) x_blk[s_next] = w_scaled[(size_t)blk * 32 + s_next];
    dp_prev[s_next] = (s_next == 0) ? 0.0f : 1e30f;
    __syncthreads();

    const u32 b_fixed = (u32)(s_next & 31u);
    const u32 s_low   = (u32)(s_next >> 5);
    for (int t = 0; t < 16; ++t) {
        const float x0 = x_blk[t * 2 + 0], x1 = x_blk[t * 2 + 1];
        float best_c = 1e30f; u8 best_prev = 0;
#pragma unroll
        for (int p = 0; p < 32; ++p) {
            const u32 sp = ((u32)p << 3) | s_low;
            const float pc = dp_prev[sp];
            if (pc < 1e29f) {
                float z0, z1;
                keyed_ih_raw((sp << 5) | b_fixed, k0, k1, k2, k3, z0, z1);
                float e0 = x0 - z0, e1 = x1 - z1;
                float c = pc + e0 * e0 + e1 * e1;
                if (c < best_c) { best_c = c; best_prev = (u8)sp; }
            }
        }
        dp_curr[s_next] = best_c;
        backptr[t][s_next] = best_prev;
        __syncthreads();
        dp_prev[s_next] = dp_curr[s_next];
        __syncthreads();
    }
    if (s_next == 0) {
        int cur = 0; float bc = dp_prev[0];
        for (int s = 1; s < 256; ++s) if (dp_prev[s] < bc) { bc = dp_prev[s]; cur = s; }
        float* dst_w = w_hat_raw + (size_t)blk * 32;
        u8* dst_b = syms_out + (size_t)blk * 16;
        for (int t = 15; t >= 0; --t) {
            u32 prev = backptr[t][cur];
            u32 b = (u32)(cur & 31u);
            float z0, z1;
            keyed_ih_raw((prev << 5) | b, k0, k1, k2, k3, z0, z1);
            dst_w[t * 2 + 0] = z0; dst_w[t * 2 + 1] = z1; dst_b[t] = (u8)b;
            cur = (int)prev;
        }
    }
}

__global__ void decode_256s_2b_sc16_rows_fp16_kernel(
    const uint4* __restrict__ q_u4, const u16* __restrict__ sc_row,
    u32* __restrict__ out_fp16x2, int r_start, int r_count, int k
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    const int pgroups = k >> 8, r_tiles = r_count >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r_tiles * pgroups * 32) return;
    const int lane = tid & 31, blk = tid >> 5, pg = blk % pgroups, rt_local = blk / pgroups;
    const int rt_global = (r_start >> 4) + rt_local;
    const int g = lane >> 2, t = lane & 3, k_pairs = k >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r_local = rt_local * 16 + half * 8 + g;
        const int r_global = r_start + r_local;
        const u16 sf = sc_row[r_global];
        const u32 sc2 = (u32)sf | ((u32)sf << 16);
        const uint4 a = q_u4[(((size_t)rt_global * pgroups + pg) * 2 + half) * 32 + lane];
        for (int gi = 0; gi < 2; ++gi) {
            const u32 lo = (gi == 0) ? a.x : a.z;
            const u32 hi = (gi == 0) ? a.y : a.w;
            u32 w = 0u; // ShortChain-16: ZERO cross-lane shfl_up dependency!
            u32* dst = out_fp16x2 + (size_t)r_local * k_pairs + (((pg * 2 + gi) << 7) + (t << 5)) / 2;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w = step_w12(w, lo >> (4 * i));
                dst[i] = wb_f16x2_mul(keyed_ih_f16x2(w, k0, k1, k2, k3), sc2);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w = step_w12(w, hi >> (4 * i));
                dst[i + 8] = wb_f16x2_mul(keyed_ih_f16x2(w, k0, k1, k2, k3), sc2);
            }
        }
    }
}

__global__ void decode_256s_2p5_sc16_rows_fp16_kernel(
    const uint4* __restrict__ q_u4, const u32* __restrict__ q_u1, const u16* __restrict__ sc_row,
    u32* __restrict__ out_fp16x2, int r_start, int r_count, int k
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    const int pgroups = k >> 8, r_tiles = r_count >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r_tiles * pgroups * 32) return;
    const int lane = tid & 31, blk = tid >> 5, pg = blk % pgroups, rt_local = blk / pgroups;
    const int rt_global = (r_start >> 4) + rt_local;
    const int g = lane >> 2, t = lane & 3, k_pairs = k >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r_local = rt_local * 16 + half * 8 + g;
        const int r_global = r_start + r_local;
        const u16 sf = sc_row[r_global];
        const u32 sc2 = (u32)sf | ((u32)sf << 16);
        const size_t idx = (((size_t)rt_global * pgroups + pg) * 2 + half) * 32 + lane;
        const uint4 a = q_u4[idx];
        const u32 b = q_u1[idx];
        for (int gi = 0; gi < 2; ++gi) {
            const u32 lo  = (gi == 0) ? a.x : ((a.z >> 16) | (a.w << 16));
            const u32 mid = (gi == 0) ? a.y : ((a.w >> 16) | (b << 16));
            const u32 hi  = (gi == 0) ? (a.z & 0xFFFFu) : (b >> 16);
            u32 w = 0u; // ShortChain-16: ZERO cross-lane shfl_up dependency!
            u32* dst = out_fp16x2 + (size_t)r_local * k_pairs + (((pg * 2 + gi) << 7) + (t << 5)) / 2;
            u32 m3 = mid >> 3;
            u32 s6 = (lo >> 30) | ((mid & 7u) << 2);
            u32 rm = (mid >> 28) | (hi << 4);
            u32 syms[16] = {
                lo & 31u, bfe5(lo, 5), bfe5(lo, 10), bfe5(lo, 15), bfe5(lo, 20), bfe5(lo, 25),
                s6,
                m3 & 31u, bfe5(m3, 5), bfe5(m3, 10), bfe5(m3, 15), bfe5(m3, 20),
                rm & 31u, bfe5(rm, 5), bfe5(rm, 10), bfe5(rm, 15)
            };
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                w = step_w13(w, syms[i]);
                dst[i] = wb_f16x2_mul(keyed_ih_f16x2(w, k0, k1, k2, k3), sc2);
            }
        }
    }
}

template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2b_sc16_gemv_kernel(
    const uint4* __restrict__ q_u4,
    const u16* __restrict__ sc_row,
    const u32* __restrict__ x_fp16x2,
    u16* __restrict__ y_fp16,
    float* __restrict__ tmp,
    int rows, int k, int split
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[4096]; // 16 KB SMEM/LDS!
    for (int idx = threadIdx.x; idx < 4096; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = total_rt * split;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int rt = task % total_rt;
        const int part = task / total_rt;
        const int r0 = rt * 16 + g, r1 = r0 + 8;
        const int start = (pgroups * part) / split, end = (pgroups * (part + 1)) / split;
        if (start >= end) continue;

        float tot0 = 0.0f, tot1 = 0.0f;
        for (int pg = start; pg < end; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const uint4 a0 = WB_LDG(q_u4 + (blk * 2 + 0) * 32 + lane);
            const uint4 a1 = WB_LDG(q_u4 + (blk * 2 + 1) * 32 + lane);

            #define DO_2B_SC16_GRP(LO0, HI0, LO1, HI1, XOFF) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 12)); \
                u32 w0 = 0u, w1 = 0u; \
                u32 acc0 = 0u, acc1 = 0u; \
                DP2B_STEP_DUAL(acc0, w0, (LO0)       , acc1, w1, (LO1)       , xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >>  4, acc1, w1, (LO1) >>  4, xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >>  8 , acc1, w1, (LO1) >>  8 , xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 12, acc1, w1, (LO1) >> 12, xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 16 , acc1, w1, (LO1) >> 16 , xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 20, acc1, w1, (LO1) >> 20, xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (LO0) >> 24 , acc1, w1, (LO1) >> 24 , xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (LO0) >> 28, acc1, w1, (LO1) >> 28, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0)       , acc1, w1, (HI1)       , xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >>  4, acc1, w1, (HI1) >>  4, xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >>  8 , acc1, w1, (HI1) >>  8 , xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 12, acc1, w1, (HI1) >> 12, xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 16 , acc1, w1, (HI1) >> 16 , xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 20, acc1, w1, (HI1) >> 20, xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP2B_STEP_DUAL(acc0, w0, (HI0) >> 24 , acc1, w1, (HI1) >> 24 , xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP2B_STEP_LUT(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut); } \
                else                       { DP2B_STEP_DUAL(acc0, w0, (HI0) >> 28, acc1, w1, (HI1) >> 28, xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 += dp_h2_sum(acc0); \
                tot1 += dp_h2_sum(acc1); \
            } while(0)

            DO_2B_SC16_GRP(a0.x, a0.y, a1.x, a1.y, (((pg * 2)     << 7) + (t << 5)) >> 1);
            DO_2B_SC16_GRP(a0.z, a0.w, a1.z, a1.w, (((pg * 2 + 1) << 7) + (t << 5)) >> 1);
            #undef DO_2B_SC16_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            tot0 *= dp_f32(WB_LDG(sc_row + r0));
            tot1 *= dp_f32(WB_LDG(sc_row + r1));
            if (split == 1) { y_fp16[r0] = dp_f16(tot0); y_fp16[r1] = dp_f16(tot1); }
            else { tmp[(size_t)part * rows + r0] = tot0; tmp[(size_t)part * rows + r1] = tot1; }
        }
    }
}

template <int WARPS, int MIN_BLKS, int RATIO>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLKS)
f2_256s_2p5_sc16_gemv_kernel(
    const uint4* __restrict__ q_u4, const u32* __restrict__ q_u1,
    const u16* __restrict__ sc_row,
    const u32* __restrict__ x_fp16x2,
    u16* __restrict__ y_fp16,
    float* __restrict__ tmp,
    int rows, int k, int split
) {
    const u32 k0 = d_256s_k0, k1 = d_256s_k1, k2 = d_256s_k2, k3 = d_256s_k3;
    __shared__ u32 smem_lut[8192]; // 32 KB SMEM!
    for (int idx = threadIdx.x; idx < 8192; idx += WARPS * 32) {
        smem_lut[idx] = keyed_ih_f16x2((u32)idx, k0, k1, k2, k3);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int pgroups = k >> 8;
    const int total_rt = rows >> 4;
    const int total_tasks = total_rt * split;

    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int rt = task % total_rt;
        const int part = task / total_rt;
        const int r0 = rt * 16 + g, r1 = r0 + 8;
        const int start = (pgroups * part) / split, end = (pgroups * (part + 1)) / split;
        if (start >= end) continue;

        float tot0 = 0.0f, tot1 = 0.0f;
        for (int pg = start; pg < end; ++pg) {
            const size_t blk = (size_t)rt * pgroups + pg;
            const size_t i0 = (blk * 2 + 0) * 32 + lane, i1 = (blk * 2 + 1) * 32 + lane;
            const uint4 a0 = WB_LDG(q_u4 + i0); const u32 b0 = WB_LDG(q_u1 + i0);
            const uint4 a1 = WB_LDG(q_u4 + i1); const u32 b1 = WB_LDG(q_u1 + i1);

            #define DO_25_SC16_GRP(LO0, MID0, HI0, LO1, MID1, HI1, XOFF) do { \
                const uint4 xv0 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 0)); \
                const uint4 xv1 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 4)); \
                const uint4 xv2 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 8)); \
                const uint4 xv3 = WB_LDG(reinterpret_cast<const uint4*>(x_fp16x2 + (XOFF) + 12)); \
                u32 w0 = 0u, w1 = 0u; \
                u32 acc0 = 0u, acc1 = 0u; \
                u32 m3_0 = (MID0) >> 3, m3_1 = (MID1) >> 3; \
                u32 s6_0 = ((LO0) >> 30) | (((MID0) & 7u) << 2); \
                u32 s6_1 = ((LO1) >> 30) | (((MID1) & 7u) << 2); \
                u32 rm_0 = ((MID0) >> 28) | ((HI0) << 4); \
                u32 rm_1 = ((MID1) >> 28) | ((HI1) << 4); \
                DP25_STEP_DUAL(acc0, w0, (LO0) & 31u,     acc1, w1, (LO1) & 31u,     xv0.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 5), acc1, w1, bfe5(LO1, 5), xv0.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 10), acc1, w1, bfe5(LO1, 10), xv0.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 15), acc1, w1, bfe5(LO1, 15), xv0.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 20), acc1, w1, bfe5(LO1, 20), xv1.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(LO0, 25), acc1, w1, bfe5(LO1, 25), xv1.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, s6_0,            acc1, w1, s6_1,            xv1.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, m3_0 & 31u, acc1, w1, m3_1 & 31u, xv1.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 5), acc1, w1, bfe5(m3_1, 5), xv2.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 10), acc1, w1, bfe5(m3_1, 10), xv2.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 15), acc1, w1, bfe5(m3_1, 15), xv2.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(m3_0, 20), acc1, w1, bfe5(m3_1, 20), xv2.w, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, rm_0 & 31u,      acc1, w1, rm_1 & 31u,      xv3.x, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 75) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 5), acc1, w1, bfe5(rm_1, 5), xv3.y, smem_lut, k0, k1, k2, k3); } \
                DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 10), acc1, w1, bfe5(rm_1, 10), xv3.z, smem_lut, k0, k1, k2, k3); \
                if constexpr (RATIO >= 62) { DP25_STEP_LUT(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut); } \
                else                       { DP25_STEP_DUAL(acc0, w0, bfe5(rm_0, 15), acc1, w1, bfe5(rm_1, 15), xv3.w, smem_lut, k0, k1, k2, k3); } \
                tot0 += dp_h2_sum(acc0); \
                tot1 += dp_h2_sum(acc1); \
            } while(0)

            DO_25_SC16_GRP(a0.x, a0.y, a0.z & 0xffffu, a1.x, a1.y, a1.z & 0xffffu, (((pg * 2) << 7) + (t << 5)) >> 1);
            const u32 lo0_1 = (a0.z >> 16) | (a0.w << 16), mid0_1 = (a0.w >> 16) | (b0 << 16), hi0_1 = b0 >> 16;
            const u32 lo1_1 = (a1.z >> 16) | (a1.w << 16), mid1_1 = (a1.w >> 16) | (b1 << 16), hi1_1 = b1 >> 16;
            DO_25_SC16_GRP(lo0_1, mid0_1, hi0_1, lo1_1, mid1_1, hi1_1, (((pg * 2 + 1) << 7) + (t << 5)) >> 1);
            #undef DO_25_SC16_GRP
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            tot0 *= dp_f32(WB_LDG(sc_row + r0));
            tot1 *= dp_f32(WB_LDG(sc_row + r1));
            if (split == 1) { y_fp16[r0] = dp_f16(tot0); y_fp16[r1] = dp_f16(tot1); }
            else { tmp[(size_t)part * rows + r0] = tot0; tmp[(size_t)part * rows + r1] = tot1; }
        }
    }
}

static int g_dp_sms = 0;
static void ensure_dp_init() {
    if (g_dp_sms > 0) return;
    int dev = 0;
    WB_GET_DEVICE(&dev);
    WB_GET_MP_COUNT(&g_dp_sms, dev);
    if (g_dp_sms <= 0) g_dp_sms = 28;
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_dualpipe_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_dualpipe_kernel<16, 2, 75>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_dualpipe_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_dualpipe_kernel<16, 2, 75>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_moe_b1_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_moe_b1_kernel<16, 2, 75>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_moe_b1_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_moe_b1_kernel<16, 2, 75>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_sc16_gemv_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2b_sc16_gemv_kernel<16, 2, 75>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_sc16_gemv_kernel<16, 2, 62>), 100);
    WB_FUNC_SET_SMEM_CARVEOUT((f2_256s_2p5_sc16_gemv_kernel<16, 2, 75>), 100);
}

extern "C" {

void f2_256s_set_vault_keys(u32 k0, u32 k1, u32 k2, u32 k3) {
    u32 k0_odd = k0 | 1u;
    WB_MEMCPY_TO_SYMBOL(d_256s_k0, &k0_odd, sizeof(u32));
    WB_MEMCPY_TO_SYMBOL(d_256s_k1, &k1, sizeof(u32));
    WB_MEMCPY_TO_SYMBOL(d_256s_k2, &k2, sizeof(u32));
    WB_MEMCPY_TO_SYMBOL(d_256s_k3, &k3, sizeof(u32));
}

void launch_viterbi_256s_2b(const float* w_scaled, float* w_hat_raw, u8* syms_out, int n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    viterbi256_2b_keyed_kernel<<<n_blocks, 256, 0, (wb_stream_t)stream>>>(w_scaled, w_hat_raw, syms_out, n_blocks);
}

void launch_pack_256s_2b(const u8* syms, uint4* q_u4, int rows, int k, void* stream) {
    const int total = (rows >> 4) * (k >> 8) * 32;
    pack_256s_2b_tiled_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(syms, q_u4, rows, k);
}

void launch_decode_256s_2b_rows(const uint4* q_u4, const u16* s, u32* out_fp16x2, int r_start, int r_count, int k, void* stream) {
    const int total = (r_count >> 4) * (k >> 8) * 32;
    decode_256s_2b_rows_fp16_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(q_u4, s, out_fp16x2, r_start, r_count, k);
}

void launch_f2_256s_2b_b1(
    const uint4* q_u4, const u16* s, const u16* x, u16* y, float* tmp,
    int rows, int k, int split_override, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    const int pgroups = k >> 8;
    int sp = split_override;
    int target_grid = 2 * g_dp_sms;
    if (sp <= 0) {
        if (rows >= 30000)      { sp = 1; target_grid = g_dp_sms; }
        else if (k >= 16000)    { sp = 8; target_grid = 2 * g_dp_sms; }
        else if (rows >= 16000) { sp = 2; target_grid = 2 * g_dp_sms; }
        else if (rows >= 12000) { sp = 1; target_grid = g_dp_sms; }
        else                    { sp = 4; target_grid = 2 * g_dp_sms; }
    }
    if (sp > pgroups) sp = pgroups > 0 ? pgroups : 1;
    int max_grid = ((rows >> 4) * sp + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2b_dualpipe_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, s, x32, y, tmp, rows, k, sp);
    else             f2_256s_2b_dualpipe_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, s, x32, y, tmp, rows, k, sp);
    if (sp > 1) dp_reduce_fp16_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(tmp, y, rows, sp);
}

void launch_viterbi_256s_2p5(const float* w_scaled, float* w_hat_raw, u8* syms_out, int n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    viterbi256_2p5_keyed_kernel<<<n_blocks, 256, 0, (wb_stream_t)stream>>>(w_scaled, w_hat_raw, syms_out, n_blocks);
}

void launch_pack_256s_2p5(const u8* syms, uint4* q_u4, u32* q_u1, int rows, int k, void* stream) {
    const int total = (rows >> 4) * (k >> 8) * 32;
    pack_256s_2p5_tiled_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(syms, q_u4, q_u1, rows, k);
}

void launch_decode_256s_2p5_rows(const uint4* q_u4, const u32* q_u1, const u16* s, u32* out_fp16x2, int r_start, int r_count, int k, void* stream) {
    const int total = (r_count >> 4) * (k >> 8) * 32;
    decode_256s_2p5_rows_fp16_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(q_u4, q_u1, s, out_fp16x2, r_start, r_count, k);
}

void launch_f2_256s_2p5_b1(
    const uint4* q_u4, const u32* q_u1, const u16* s, const u16* x, u16* y, float* tmp,
    int rows, int k, int split_override, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    const int pgroups = k >> 8;
    int sp = split_override;
    int target_grid = 2 * g_dp_sms;
    if (sp <= 0) {
        if (rows >= 30000)      { sp = 1; target_grid = g_dp_sms; }
        else if (k >= 16000)    { sp = 8; target_grid = 2 * g_dp_sms; }
        else if (rows >= 16000) { sp = 2; target_grid = 2 * g_dp_sms; }
        else if (rows >= 12000) { sp = 1; target_grid = g_dp_sms; }
        else                    { sp = 4; target_grid = 2 * g_dp_sms; }
    }
    if (sp > pgroups) sp = pgroups > 0 ? pgroups : 1;
    int max_grid = ((rows >> 4) * sp + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2p5_dualpipe_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, q_u1, s, x32, y, tmp, rows, k, sp);
    else             f2_256s_2p5_dualpipe_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, q_u1, s, x32, y, tmp, rows, k, sp);
    if (sp > 1) dp_reduce_fp16_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(tmp, y, rows, sp);
}

void launch_f2_256s_2b_moe_b1(
    const uint4* q_u4, const u16* s,
    const u16* x, const int64_t* top_k_idx, u16* y,
    int rows, int k, int top_k, int x_batched, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    int target_grid = 2 * g_dp_sms;
    int max_grid = (top_k * (rows >> 4) + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2b_moe_b1_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, s, x32, top_k_idx, y, rows, k, top_k, x_batched);
    else             f2_256s_2b_moe_b1_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, s, x32, top_k_idx, y, rows, k, top_k, x_batched);
}

void launch_f2_256s_2p5_moe_b1(
    const uint4* q_u4, const u32* q_u1, const u16* s,
    const u16* x, const int64_t* top_k_idx, u16* y,
    int rows, int k, int top_k, int x_batched, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    int target_grid = 2 * g_dp_sms;
    int max_grid = (top_k * (rows >> 4) + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2p5_moe_b1_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, q_u1, s, x32, top_k_idx, y, rows, k, top_k, x_batched);
    else             f2_256s_2p5_moe_b1_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, q_u1, s, x32, top_k_idx, y, rows, k, top_k, x_batched);
}

void launch_f2_moe_act_pad_fp16(
    const u16* y_gu, u16* act_out, int top_k, int inter, int dn_k_pad, int act_type, void* stream_ptr
) {
    const int total = top_k * dn_k_pad;
    if (total <= 0) return;
    f2_moe_act_pad_fp16_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(
        y_gu, act_out, top_k, inter, dn_k_pad, act_type
    );
}

void launch_f2_moe_weighted_reduce(
    const u16* y_dn, const void* w_ptr, u16* out,
    int top_k, int rows, int w_is_bf16, int out_is_bf16, void* stream_ptr
) {
    if (rows <= 0) return;
    f2_moe_weighted_reduce_kernel<<<(rows + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(
        y_dn, w_ptr, out, top_k, rows, w_is_bf16, out_is_bf16
    );
}

// --- Part D extern "C" launchers: v0.8 ShortChain-16 (zero-shfl, zero-s0, per-row sc_row) ---
void launch_viterbi_256s_2b_sc16(const float* w_scaled, float* w_hat_raw, u8* syms_out, int n_chains, void* stream) {
    if (n_chains <= 0) return;
    viterbi256_2b_sc16_kernel<<<n_chains, 256, 0, (wb_stream_t)stream>>>(w_scaled, w_hat_raw, syms_out, n_chains);
}

void launch_viterbi_256s_2p5_sc16(const float* w_scaled, float* w_hat_raw, u8* syms_out, int n_chains, void* stream) {
    if (n_chains <= 0) return;
    viterbi256_2p5_sc16_kernel<<<n_chains, 256, 0, (wb_stream_t)stream>>>(w_scaled, w_hat_raw, syms_out, n_chains);
}

void launch_decode_256s_2b_sc16_rows(const uint4* q_u4, const u16* sc_row, u32* out_fp16x2, int r_start, int r_count, int k, void* stream) {
    const int total = (r_count >> 4) * (k >> 8) * 32;
    decode_256s_2b_sc16_rows_fp16_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(q_u4, sc_row, out_fp16x2, r_start, r_count, k);
}

void launch_decode_256s_2p5_sc16_rows(const uint4* q_u4, const u32* q_u1, const u16* sc_row, u32* out_fp16x2, int r_start, int r_count, int k, void* stream) {
    const int total = (r_count >> 4) * (k >> 8) * 32;
    decode_256s_2p5_sc16_rows_fp16_kernel<<<(total + 255) / 256, 256, 0, (wb_stream_t)stream>>>(q_u4, q_u1, sc_row, out_fp16x2, r_start, r_count, k);
}

void launch_f2_256s_2b_sc16_b1(
    const uint4* q_u4, const u16* sc_row, const u16* x, u16* y, float* tmp,
    int rows, int k, int split_override, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    const int pgroups = k >> 8;
    int sp = split_override;
    int target_grid = 2 * g_dp_sms;
    if (sp <= 0) {
        if (rows >= 30000)      { sp = 1; target_grid = g_dp_sms; }
        else if (k >= 16000)    { sp = 8; target_grid = 2 * g_dp_sms; }
        else if (rows >= 16000) { sp = 2; target_grid = 2 * g_dp_sms; }
        else if (rows >= 12000) { sp = 1; target_grid = g_dp_sms; }
        else                    { sp = 4; target_grid = 2 * g_dp_sms; }
    }
    if (sp > pgroups) sp = pgroups > 0 ? pgroups : 1;
    int max_grid = ((rows >> 4) * sp + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2b_sc16_gemv_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, sc_row, x32, y, tmp, rows, k, sp);
    else             f2_256s_2b_sc16_gemv_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, sc_row, x32, y, tmp, rows, k, sp);
    if (sp > 1) dp_reduce_fp16_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(tmp, y, rows, sp);
}

void launch_f2_256s_2p5_sc16_b1(
    const uint4* q_u4, const u32* q_u1, const u16* sc_row, const u16* x, u16* y, float* tmp,
    int rows, int k, int split_override, int ratio, void* stream_ptr
) {
    ensure_dp_init();
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    const int pgroups = k >> 8;
    int sp = split_override;
    int target_grid = 2 * g_dp_sms;
    if (sp <= 0) {
        if (rows >= 30000)      { sp = 1; target_grid = g_dp_sms; }
        else if (k >= 16000)    { sp = 8; target_grid = 2 * g_dp_sms; }
        else if (rows >= 16000) { sp = 2; target_grid = 2 * g_dp_sms; }
        else if (rows >= 12000) { sp = 1; target_grid = g_dp_sms; }
        else                    { sp = 4; target_grid = 2 * g_dp_sms; }
    }
    if (sp > pgroups) sp = pgroups > 0 ? pgroups : 1;
    int max_grid = ((rows >> 4) * sp + 15) / 16;
    int grid = target_grid < max_grid ? target_grid : max_grid;
    if (grid < 1) grid = 1;
    if (ratio >= 75) f2_256s_2p5_sc16_gemv_kernel<16, 2, 75><<<grid, 512, 0, stream>>>(q_u4, q_u1, sc_row, x32, y, tmp, rows, k, sp);
    else             f2_256s_2p5_sc16_gemv_kernel<16, 2, 62><<<grid, 512, 0, stream>>>(q_u4, q_u1, sc_row, x32, y, tmp, rows, k, sp);
    if (sp > 1) dp_reduce_fp16_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(tmp, y, rows, sp);
}

}
