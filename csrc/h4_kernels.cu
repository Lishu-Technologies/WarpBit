#include "warpbit_compat.h"
#include <stdint.h>

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned char u8;

__device__ __forceinline__ float h4_f32(u16 v) { return wb_f16_to_f32(v); }

__device__ __forceinline__ u16 h4_f16(float v) { return wb_f32_to_f16(v); }

// Fast register-only INT4 (u in 0..15) -> signed fp16x2 (u - 8) using lop3 + sub.f16x2!
// Layout of packed u32 q:
//   shift=0  -> bits [0..3]=u0,   [16..19]=u1
//   shift=4  -> bits [4..7]=u2,   [20..23]=u3
//   shift=8  -> bits [8..11]=u4,  [24..27]=u5
//   shift=12 -> bits [12..15]=u6, [28..31]=u7
__device__ __forceinline__ u32 dequant_pair_s0(u32 q) {
    u32 h = wb_lop3_ea(q, 0x000F000Fu, 0x64006400u);
    // Subtract 1032.0 (1024 + 8) in fp16x2: -1032.0 = 0xE408
    return wb_f16x2_add(h, 0xE408E408u);
}

__device__ __forceinline__ u32 dequant_pair_shift(u32 q, int shift) {
    u32 qs = q >> shift;
    return dequant_pair_s0(qs);
}

__device__ __forceinline__ void mma_f16(
    float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // Turing (sm_75) stub: allows h4_pack_tiled & F2-Chirp quantization on T4 without sm_80 MMA
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Block-128 Fast Walsh-Hadamard Transform (normalized by 1/sqrt(128)) on x[M, K] FP16 -> out[M, K] FP16.
// 1 warp (32 threads) processes ONE 128-element block (4 floats/thread):
//   2 local butterfly stages (size 2, 4) + 5 warp-shuffle stages (__shfl_xor_sync 1,2,4,8,16) = ZERO shared memory!
__global__ void h4_fwht128_fp16_kernel(
    const u16* __restrict__ x_in,
    u16* __restrict__ x_out,
    int total_blocks
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t)warp_id * 128 + lane * 4;

    // Load 4 fp16 values (64-bit coalesced load)
    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    float v0 = h4_f32((u16)(raw.x & 0xffffu));
    float v1 = h4_f32((u16)(raw.x >> 16));
    float v2 = h4_f32((u16)(raw.y & 0xffffu));
    float v3 = h4_f32((u16)(raw.y >> 16));

    // Stage 1 (stride 1)
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    // Stage 2 (stride 2)
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    // Stages 3..7 (strides 4, 8, 16, 32, 64 across 32 lanes via __shfl_xor_sync!)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        float o0 = WB_SHFL_XOR_32(v0, mask);
        float o1 = WB_SHFL_XOR_32(v1, mask);
        float o2 = WB_SHFL_XOR_32(v2, mask);
        float o3 = WB_SHFL_XOR_32(v3, mask);
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }

    // Normalize by 1/sqrt(128) = 0.08838834764831845f
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    uint2 out;
    out.x = (u32)h4_f16(v0 * INV_SQRT128) | ((u32)h4_f16(v1 * INV_SQRT128) << 16);
    out.y = (u32)h4_f16(v2 * INV_SQRT128) | ((u32)h4_f16(v3 * INV_SQRT128) << 16);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

__device__ __forceinline__ void fwht128_inreg(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        float o0 = WB_SHFL_XOR_32(v0, mask);
        float o1 = WB_SHFL_XOR_32(v1, mask);
        float o2 = WB_SHFL_XOR_32(v2, mask);
        float o3 = WB_SHFL_XOR_32(v3, mask);
        v0 = o0 + sgn * v0;
        v1 = o1 + sgn * v1;
        v2 = o2 + sgn * v2;
        v3 = o3 + sgn * v3;
    }
}

__device__ __forceinline__ float f2_chirp_sign128(int idx) {
    int q = (((idx >> 0) & 1) & ((idx >> 1) & 1))
          ^ (((idx >> 2) & 1) & ((idx >> 3) & 1))
          ^ (((idx >> 4) & 1) & ((idx >> 5) & 1))
          ^ ((idx >> 6) & 1);
    return q ? -1.0f : 1.0f;
}

// WarpBit v0.6 Mod-01 Zero-SMEM Register-Only F2-Chirp Transform: x_out = x_in @ (H_128 @ diag(D_F2) @ H_128)
// 1 warp (32 threads) processes ONE 128-element block entirely in registers (~3.5 us, 8x faster than cuBLAS bmm!)
__global__ void h4_f2chirp128_fp16_kernel(
    const u16* __restrict__ x_in,
    u16* __restrict__ x_out,
    int total_blocks
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    float v0 = h4_f32((u16)(raw.x & 0xffffu));
    float v1 = h4_f32((u16)(raw.x >> 16));
    float v2 = h4_f32((u16)(raw.y & 0xffffu));
    float v3 = h4_f32((u16)(raw.y >> 16));

    fwht128_inreg(v0, v1, v2, v3, lane);
    v0 *= f2_chirp_sign128(i0 + 0);
    v1 *= f2_chirp_sign128(i0 + 1);
    v2 *= f2_chirp_sign128(i0 + 2);
    v3 *= f2_chirp_sign128(i0 + 3);
    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_128 = 0.0078125f;
    uint2 out;
    out.x = (u32)h4_f16(v0 * INV_128) | ((u32)h4_f16(v1 * INV_128) << 16);
    out.y = (u32)h4_f16(v2 * INV_128) | ((u32)h4_f16(v3 * INV_128) << 16);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

__global__ void h4_f2chirp128_bf16_kernel(
    const wb_bf16* __restrict__ x_in,
    wb_bf16* __restrict__ x_out,
    int total_blocks
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    const wb_bf162* p2 = reinterpret_cast<const wb_bf162*>(&raw);
    float2 f01 = wb_bf162_to_f32x2(p2[0]);
    float2 f23 = wb_bf162_to_f32x2(p2[1]);
    float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

    fwht128_inreg(v0, v1, v2, v3, lane);
    v0 *= f2_chirp_sign128(i0 + 0);
    v1 *= f2_chirp_sign128(i0 + 1);
    v2 *= f2_chirp_sign128(i0 + 2);
    v3 *= f2_chirp_sign128(i0 + 3);
    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_128 = 0.0078125f;
    uint2 out;
    wb_bf162* o2 = reinterpret_cast<wb_bf162*>(&out);
    o2[0] = wb_f32x2_to_bf162(v0 * INV_128, v1 * INV_128);
    o2[1] = wb_f32x2_to_bf162(v2 * INV_128, v3 * INV_128);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

__device__ __forceinline__ float keyed_rand_sign128(int idx, u32 m0, u32 m1, u32 m2, u32 m3) {
    int w = idx >> 5;
    u32 word = (w == 0) ? m0 : ((w == 1) ? m1 : ((w == 2) ? m2 : m3));
    return ((word >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float v7_rand_sign128(int idx) {
    // Deterministic 128-bit Rademacher sign vector derived from SHA256("WarpBit-v0.7-RandSign-H128")
    return keyed_rand_sign128(idx, 0x5e014053u, 0x26d1fb64u, 0x29f5f284u, 0x86e7ad3au);
}

// WarpBit v0.9 VaultKey v2: Key-by-value Rand-Sign H_128 (ZERO __constant__ races, 0% overhead, H4+256S!)
__global__ void h4_randh128_keyed_fp16_kernel(
    const u16* __restrict__ x_in,
    u16* __restrict__ x_out,
    int total_blocks,
    u32 m0, u32 m1, u32 m2, u32 m3
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    float v0 = h4_f32((u16)(raw.x & 0xffffu)) * keyed_rand_sign128(i0 + 0, m0, m1, m2, m3);
    float v1 = h4_f32((u16)(raw.x >> 16))     * keyed_rand_sign128(i0 + 1, m0, m1, m2, m3);
    float v2 = h4_f32((u16)(raw.y & 0xffffu)) * keyed_rand_sign128(i0 + 2, m0, m1, m2, m3);
    float v3 = h4_f32((u16)(raw.y >> 16))     * keyed_rand_sign128(i0 + 3, m0, m1, m2, m3);

    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    uint2 out;
    out.x = (u32)h4_f16(v0 * INV_SQRT128) | ((u32)h4_f16(v1 * INV_SQRT128) << 16);
    out.y = (u32)h4_f16(v2 * INV_SQRT128) | ((u32)h4_f16(v3 * INV_SQRT128) << 16);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

__global__ void h4_randh128_keyed_bf16_kernel(
    const wb_bf16* __restrict__ x_in,
    wb_bf16* __restrict__ x_out,
    int total_blocks,
    u32 m0, u32 m1, u32 m2, u32 m3
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    const wb_bf162* p2 = reinterpret_cast<const wb_bf162*>(&raw);
    float2 f01 = wb_bf162_to_f32x2(p2[0]);
    float2 f23 = wb_bf162_to_f32x2(p2[1]);
    float v0 = f01.x * keyed_rand_sign128(i0 + 0, m0, m1, m2, m3);
    float v1 = f01.y * keyed_rand_sign128(i0 + 1, m0, m1, m2, m3);
    float v2 = f23.x * keyed_rand_sign128(i0 + 2, m0, m1, m2, m3);
    float v3 = f23.y * keyed_rand_sign128(i0 + 3, m0, m1, m2, m3);

    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    uint2 out;
    wb_bf162* o2 = reinterpret_cast<wb_bf162*>(&out);
    o2[0] = wb_f32x2_to_bf162(v0 * INV_SQRT128, v1 * INV_SQRT128);
    o2[1] = wb_f32x2_to_bf162(v2 * INV_SQRT128, v3 * INV_SQRT128);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

// WarpBit v0.7 Ultra-Lean Single-Pass Random-Sign Hadamard-128: x_out = (x_in * s_v7) @ H_128 / sqrt(128)
// 1x FWHT (7 butterfly stages -> 2x faster than F2-Chirp, 128/128 full support, exact orthogonality R R^T = I!)
__global__ void h4_randh128_fp16_kernel(
    const u16* __restrict__ x_in,
    u16* __restrict__ x_out,
    int total_blocks
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    float v0 = h4_f32((u16)(raw.x & 0xffffu)) * v7_rand_sign128(i0 + 0);
    float v1 = h4_f32((u16)(raw.x >> 16))     * v7_rand_sign128(i0 + 1);
    float v2 = h4_f32((u16)(raw.y & 0xffffu)) * v7_rand_sign128(i0 + 2);
    float v3 = h4_f32((u16)(raw.y >> 16))     * v7_rand_sign128(i0 + 3);

    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    uint2 out;
    out.x = (u32)h4_f16(v0 * INV_SQRT128) | ((u32)h4_f16(v1 * INV_SQRT128) << 16);
    out.y = (u32)h4_f16(v2 * INV_SQRT128) | ((u32)h4_f16(v3 * INV_SQRT128) << 16);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

__global__ void h4_randh128_bf16_kernel(
    const wb_bf16* __restrict__ x_in,
    wb_bf16* __restrict__ x_out,
    int total_blocks
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int i0 = lane << 2;
    const size_t base = (size_t)warp_id * 128 + i0;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    const wb_bf162* p2 = reinterpret_cast<const wb_bf162*>(&raw);
    float2 f01 = wb_bf162_to_f32x2(p2[0]);
    float2 f23 = wb_bf162_to_f32x2(p2[1]);
    float v0 = f01.x * v7_rand_sign128(i0 + 0);
    float v1 = f01.y * v7_rand_sign128(i0 + 1);
    float v2 = f23.x * v7_rand_sign128(i0 + 2);
    float v3 = f23.y * v7_rand_sign128(i0 + 3);

    fwht128_inreg(v0, v1, v2, v3, lane);

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    uint2 out;
    wb_bf162* o2 = reinterpret_cast<wb_bf162*>(&out);
    o2[0] = wb_f32x2_to_bf162(v0 * INV_SQRT128, v1 * INV_SQRT128);
    o2[1] = wb_f32x2_to_bf162(v2 * INV_SQRT128, v3 * INV_SQRT128);
    *reinterpret_cast<uint2*>(x_out + base) = out;
}

// Pack signed int8 q_int8[rows, k] (values in -8..7) into 100%-coalesced lane-major uint4 layout:
//   q_tiled shape: [rows/16, k/128, 2(r0/r1), 32(lane)] of uint4 (= 4 u32 = 32 nibbles per lane!)
// Each u32 holds 8 nibbles in Marlin-aligned order:
//   u0..u7 -> bits [0..3]=u0, [16..19]=u1, [4..7]=u2, [20..23]=u3, [8..11]=u4, [24..27]=u5, [12..15]=u6, [28..31]=u7
__global__ void h4_pack_tiled_kernel(
    const int8_t* __restrict__ q_in,
    uint4* __restrict__ q_tiled,
    int rows, int k
) {
    const int groups = k >> 7;
    const int r_tiles = rows >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = r_tiles * groups * 32;
    if (tid >= total) return;
    const int lane = tid & 31;
    const int blk = tid >> 5;
    const int grp = blk % groups;
    const int rt = blk / groups;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = (grp << 7) + (t << 5);

    for (int half = 0; half < 2; ++half) {
        const int r = rt * 16 + half * 8 + g;
        const int8_t* src = q_in + (size_t)r * k + c0;
        u32 words[4];
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const int8_t* p = src + wi * 8;
            u32 u0 = (u32)(p[0] + 8) & 15u;
            u32 u1 = (u32)(p[1] + 8) & 15u;
            u32 u2 = (u32)(p[2] + 8) & 15u;
            u32 u3 = (u32)(p[3] + 8) & 15u;
            u32 u4 = (u32)(p[4] + 8) & 15u;
            u32 u5 = (u32)(p[5] + 8) & 15u;
            u32 u6 = (u32)(p[6] + 8) & 15u;
            u32 u7 = (u32)(p[7] + 8) & 15u;
            words[wi] = u0 | (u2 << 4) | (u4 << 8) | (u6 << 12)
                      | (u1 << 16) | (u3 << 20) | (u5 << 24) | (u7 << 28);
        }
        q_tiled[((size_t)blk * 2 + half) * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

__device__ __forceinline__ float h4_dot2_f16x2(u32 a_f16x2, u32 b_f16x2) {
    float a0 = h4_f32((u16)(a_f16x2 & 0xFFFFu));
    float a1 = h4_f32((u16)(a_f16x2 >> 16));
    float b0 = h4_f32((u16)(b_f16x2 & 0xFFFFu));
    float b1 = h4_f32((u16)(b_f16x2 >> 16));
    return fmaf(a0, b0, a1 * b1);
}

__device__ __forceinline__ float h4_dot8_word(u32 w, uint4 xv) {
    float acc = 0.0f;
    acc += h4_dot2_f16x2(dequant_pair_s0(w), xv.x);
    acc += h4_dot2_f16x2(dequant_pair_shift(w, 4), xv.y);
    acc += h4_dot2_f16x2(dequant_pair_shift(w, 8), xv.z);
    acc += h4_dot2_f16x2(dequant_pair_shift(w, 12), xv.w);
    return acc;
}

__device__ __forceinline__ float h4_dot_u32_f8(u32 w, const float* __restrict__ xf) {
    // Marlin nibble order inside u32 w:
    //   u0=[0..3], u1=[16..19], u2=[4..7], u3=[20..23], u4=[8..11], u5=[24..27], u6=[12..15], u7=[28..31]
    float a = fmaf((float)((int)((w      ) & 15u) - 8), xf[0],
              fmaf((float)((int)((w >> 16) & 15u) - 8), xf[1],
              fmaf((float)((int)((w >>  4) & 15u) - 8), xf[2],
                   (float)((int)((w >> 20) & 15u) - 8) * xf[3])));
    float b = fmaf((float)((int)((w >>  8) & 15u) - 8), xf[4],
              fmaf((float)((int)((w >> 24) & 15u) - 8), xf[5],
              fmaf((float)((int)((w >> 12) & 15u) - 8), xf[6],
                   (float)((int)((w >> 28) & 15u) - 8) * xf[7])));
    return a + b;
}

// ZERO-SHARED-MEMORY, ZERO-BANK-CONFLICT, SOFTWARE-PREFETCHED Register INT4 Kernel!
//   - NVIDIA Ampere+ (sm_80+): Tensor Core mma.sync.aligned.m16n8k16
//   - AMD ROCm / Hygon DCU (HIP) & Turing (sm_75): Native 4-lane sub-warp exact FP32 FMA!
// Processes 2 row-tiles per warp (RT=2 -> 32 rows per warp, 2x reuse of activation x!)
template <int WARPS, int RT>
__global__ void __launch_bounds__(WARPS * 32)
h4_project_fp16_kernel(
    const uint4* __restrict__ q_tiled,
    const u16* __restrict__ scales,
    const u32* __restrict__ x_fp16x2,
    u16* __restrict__ y_fp16,
    float* __restrict__ tmp,
    int rows, int k, int batch, int split
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile_rows = 16 * WARPS * RT;
    const int row_blocks = (rows + tile_rows - 1) / tile_rows;
    const int tile = blockIdx.x % row_blocks;
    const int part = blockIdx.x / row_blocks;

    const int rt_base = (tile * WARPS + warp) * RT;
    const int k_pairs = k >> 1;
    const int groups = k >> 7;
    const int start = (groups * part) / split;
    const int end = (groups * (part + 1)) / split;
    if (start >= end) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const u32* vp = (g < batch) ? (x_fp16x2 + (size_t)g * k_pairs) : nullptr;

    float tot[RT][4];
    int r0_arr[RT], r1_arr[RT];
    bool ok_arr[RT];
#pragma unroll
    for (int rt_i = 0; rt_i < RT; ++rt_i) {
        r0_arr[rt_i] = (rt_base + rt_i) * 16 + g;
        r1_arr[rt_i] = r0_arr[rt_i] + 8;
        ok_arr[rt_i] = (r1_arr[rt_i] < rows);
        tot[rt_i][0] = 0.0f; tot[rt_i][1] = 0.0f; tot[rt_i][2] = 0.0f; tot[rt_i][3] = 0.0f;
    }

    // Prefetch first group
    uint4 qn0[RT], qn1[RT];
    float sn0[RT], sn1[RT];
#pragma unroll
    for (int rt_i = 0; rt_i < RT; ++rt_i) {
        if (ok_arr[rt_i]) {
            const size_t blk = (size_t)(rt_base + rt_i) * groups + start;
            qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
            qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
            sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + start]);
            sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + start]);
        }
    }

    for (int grp = start; grp < end; ++grp) {
        uint4 q0[RT], q1[RT];
        float s0[RT], s1[RT];
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            q0[rt_i] = qn0[rt_i]; q1[rt_i] = qn1[rt_i];
            s0[rt_i] = sn0[rt_i]; s1[rt_i] = sn1[rt_i];
        }
        // Issue loads for next group while Tensor Cores crunch current group!
        if (grp + 1 < end) {
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                if (ok_arr[rt_i]) {
                    const size_t blk = (size_t)(rt_base + rt_i) * groups + (grp + 1);
                    qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                    qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                    sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + (grp + 1)]);
                    sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + (grp + 1)]);
                }
            }
        }

        // Load activation x once and reuse across all RT row-tiles!
        const int x_off = ((grp << 7) + (t << 5)) >> 1;
        uint4 xv0 = vp ? *reinterpret_cast<const uint4*>(vp + x_off + 0) : make_uint4(0, 0, 0, 0);
        uint4 xv1 = vp ? *reinterpret_cast<const uint4*>(vp + x_off + 4) : make_uint4(0, 0, 0, 0);
        uint4 xv2 = vp ? *reinterpret_cast<const uint4*>(vp + x_off + 8) : make_uint4(0, 0, 0, 0);
        uint4 xv3 = vp ? *reinterpret_cast<const uint4*>(vp + x_off + 12) : make_uint4(0, 0, 0, 0);

#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            if (!ok_arr[rt_i]) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            // Word 0 (8 cols -> 2 mma)
            mma_f16(acc, dequant_pair_s0(q0[rt_i].x), dequant_pair_s0(q1[rt_i].x), dequant_pair_shift(q0[rt_i].x, 4), dequant_pair_shift(q1[rt_i].x, 4), xv0.x, xv0.y);
            mma_f16(acc, dequant_pair_shift(q0[rt_i].x, 8), dequant_pair_shift(q1[rt_i].x, 8), dequant_pair_shift(q0[rt_i].x, 12), dequant_pair_shift(q1[rt_i].x, 12), xv0.z, xv0.w);
            // Word 1
            mma_f16(acc, dequant_pair_s0(q0[rt_i].y), dequant_pair_s0(q1[rt_i].y), dequant_pair_shift(q0[rt_i].y, 4), dequant_pair_shift(q1[rt_i].y, 4), xv1.x, xv1.y);
            mma_f16(acc, dequant_pair_shift(q0[rt_i].y, 8), dequant_pair_shift(q1[rt_i].y, 8), dequant_pair_shift(q0[rt_i].y, 12), dequant_pair_shift(q1[rt_i].y, 12), xv1.z, xv1.w);
            // Word 2
            mma_f16(acc, dequant_pair_s0(q0[rt_i].z), dequant_pair_s0(q1[rt_i].z), dequant_pair_shift(q0[rt_i].z, 4), dequant_pair_shift(q1[rt_i].z, 4), xv2.x, xv2.y);
            mma_f16(acc, dequant_pair_shift(q0[rt_i].z, 8), dequant_pair_shift(q1[rt_i].z, 8), dequant_pair_shift(q0[rt_i].z, 12), dequant_pair_shift(q1[rt_i].z, 12), xv2.z, xv2.w);
            // Word 3
            mma_f16(acc, dequant_pair_s0(q0[rt_i].w), dequant_pair_s0(q1[rt_i].w), dequant_pair_shift(q0[rt_i].w, 4), dequant_pair_shift(q1[rt_i].w, 4), xv3.x, xv3.y);
            mma_f16(acc, dequant_pair_shift(q0[rt_i].w, 8), dequant_pair_shift(q1[rt_i].w, 8), dequant_pair_shift(q0[rt_i].w, 12), dequant_pair_shift(q1[rt_i].w, 12), xv3.z, xv3.w);

            tot[rt_i][0] = fmaf(s0[rt_i], acc[0], tot[rt_i][0]);
            tot[rt_i][1] = fmaf(s0[rt_i], acc[1], tot[rt_i][1]);
            tot[rt_i][2] = fmaf(s1[rt_i], acc[2], tot[rt_i][2]);
            tot[rt_i][3] = fmaf(s1[rt_i], acc[3], tot[rt_i][3]);
        }
    }

    const int b0 = 2 * t;
    const int b1 = b0 + 1;
#pragma unroll
    for (int rt_i = 0; rt_i < RT; ++rt_i) {
        if (!ok_arr[rt_i]) continue;
        const int r0 = r0_arr[rt_i], r1 = r1_arr[rt_i];
        if (split == 1) {
            if (b0 < batch) { y_fp16[(size_t)b0 * rows + r0] = h4_f16(tot[rt_i][0]); y_fp16[(size_t)b0 * rows + r1] = h4_f16(tot[rt_i][2]); }
            if (b1 < batch) { y_fp16[(size_t)b1 * rows + r0] = h4_f16(tot[rt_i][1]); y_fp16[(size_t)b1 * rows + r1] = h4_f16(tot[rt_i][3]); }
        } else {
            if (b0 < batch) { tmp[((size_t)part * batch + b0) * rows + r0] = tot[rt_i][0]; tmp[((size_t)part * batch + b0) * rows + r1] = tot[rt_i][2]; }
            if (b1 < batch) { tmp[((size_t)part * batch + b1) * rows + r0] = tot[rt_i][1]; tmp[((size_t)part * batch + b1) * rows + r1] = tot[rt_i][3]; }
        }
    }
#else
    // Native portable HIP (AMD RDNA 3/4, CDNA, Hygon DCU gfx936 wave64) & Turing path!
    // Unpacks x ONCE per group (4x fewer FP16->FP32 conversions) + low-VGPR B=1 fast path + software prefetch!
    int r0_arr[RT], r1_arr[RT];
    bool ok_arr[RT];
#pragma unroll
    for (int rt_i = 0; rt_i < RT; ++rt_i) {
        r0_arr[rt_i] = (rt_base + rt_i) * 16 + g;
        r1_arr[rt_i] = r0_arr[rt_i] + 8;
        ok_arr[rt_i] = (r1_arr[rt_i] < rows);
    }

    if (batch == 1) {
        float acc0[RT], acc1[RT];
        uint4 qn0[RT], qn1[RT];
        float sn0[RT], sn1[RT];
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            acc0[rt_i] = 0.0f;
            acc1[rt_i] = 0.0f;
            if (ok_arr[rt_i]) {
                const size_t blk = (size_t)(rt_base + rt_i) * groups + start;
                qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + start]);
                sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + start]);
            }
        }
        for (int grp = start; grp < end; ++grp) {
            uint4 q0[RT], q1[RT];
            float s0[RT], s1[RT];
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                q0[rt_i] = qn0[rt_i]; q1[rt_i] = qn1[rt_i];
                s0[rt_i] = sn0[rt_i]; s1[rt_i] = sn1[rt_i];
            }
            if (grp + 1 < end) {
#pragma unroll
                for (int rt_i = 0; rt_i < RT; ++rt_i) {
                    if (ok_arr[rt_i]) {
                        const size_t blk = (size_t)(rt_base + rt_i) * groups + (grp + 1);
                        qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                        qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                        sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + (grp + 1)]);
                        sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + (grp + 1)]);
                    }
                }
            }
            const int x_off = ((grp << 7) + (t << 5)) >> 1;
            const u32* xp = x_fp16x2 + x_off;
            uint4 xv[4];
            xv[0] = *reinterpret_cast<const uint4*>(xp + 0);
            xv[1] = *reinterpret_cast<const uint4*>(xp + 4);
            xv[2] = *reinterpret_cast<const uint4*>(xp + 8);
            xv[3] = *reinterpret_cast<const uint4*>(xp + 12);
            float xf[32];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                xf[c * 8 + 0] = h4_f32((u16)(xv[c].x & 0xFFFFu));
                xf[c * 8 + 1] = h4_f32((u16)(xv[c].x >> 16));
                xf[c * 8 + 2] = h4_f32((u16)(xv[c].y & 0xFFFFu));
                xf[c * 8 + 3] = h4_f32((u16)(xv[c].y >> 16));
                xf[c * 8 + 4] = h4_f32((u16)(xv[c].z & 0xFFFFu));
                xf[c * 8 + 5] = h4_f32((u16)(xv[c].z >> 16));
                xf[c * 8 + 6] = h4_f32((u16)(xv[c].w & 0xFFFFu));
                xf[c * 8 + 7] = h4_f32((u16)(xv[c].w >> 16));
            }
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                if (!ok_arr[rt_i]) continue;
                float d0 = h4_dot_u32_f8(q0[rt_i].x, xf + 0) + h4_dot_u32_f8(q0[rt_i].y, xf + 8)
                         + h4_dot_u32_f8(q0[rt_i].z, xf + 16) + h4_dot_u32_f8(q0[rt_i].w, xf + 24);
                float d1 = h4_dot_u32_f8(q1[rt_i].x, xf + 0) + h4_dot_u32_f8(q1[rt_i].y, xf + 8)
                         + h4_dot_u32_f8(q1[rt_i].z, xf + 16) + h4_dot_u32_f8(q1[rt_i].w, xf + 24);
                acc0[rt_i] = fmaf(s0[rt_i], d0, acc0[rt_i]);
                acc1[rt_i] = fmaf(s1[rt_i], d1, acc1[rt_i]);
            }
        }
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            if (!ok_arr[rt_i]) continue;
            float v0 = acc0[rt_i], v1 = acc1[rt_i];
            v0 += WB_SHFL_DOWN_W(v0, 2, 4);
            v0 += WB_SHFL_DOWN_W(v0, 1, 4);
            v1 += WB_SHFL_DOWN_W(v1, 2, 4);
            v1 += WB_SHFL_DOWN_W(v1, 1, 4);
            if (t == 0) {
                const int r0 = r0_arr[rt_i], r1 = r1_arr[rt_i];
                if (split == 1) {
                    y_fp16[r0] = h4_f16(v0);
                    y_fp16[r1] = h4_f16(v1);
                } else {
                    tmp[(size_t)part * rows + r0] = v0;
                    tmp[(size_t)part * rows + r1] = v1;
                }
            }
        }
    } else {
        float acc0[RT][8];
        float acc1[RT][8];
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                acc0[rt_i][b] = 0.0f;
                acc1[rt_i][b] = 0.0f;
            }
        }
        for (int grp = start; grp < end; ++grp) {
            uint4 q0[RT], q1[RT];
            float s0[RT], s1[RT];
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                if (ok_arr[rt_i]) {
                    const size_t blk = (size_t)(rt_base + rt_i) * groups + grp;
                    q0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                    q1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                    s0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + grp]);
                    s1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + grp]);
                }
            }
            const int x_off = ((grp << 7) + (t << 5)) >> 1;
            for (int b = 0; b < batch; ++b) {
                const u32* xp = x_fp16x2 + (size_t)b * k_pairs + x_off;
                uint4 xv[4];
                xv[0] = *reinterpret_cast<const uint4*>(xp + 0);
                xv[1] = *reinterpret_cast<const uint4*>(xp + 4);
                xv[2] = *reinterpret_cast<const uint4*>(xp + 8);
                xv[3] = *reinterpret_cast<const uint4*>(xp + 12);
                float xf[32];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    xf[c * 8 + 0] = h4_f32((u16)(xv[c].x & 0xFFFFu));
                    xf[c * 8 + 1] = h4_f32((u16)(xv[c].x >> 16));
                    xf[c * 8 + 2] = h4_f32((u16)(xv[c].y & 0xFFFFu));
                    xf[c * 8 + 3] = h4_f32((u16)(xv[c].y >> 16));
                    xf[c * 8 + 4] = h4_f32((u16)(xv[c].z & 0xFFFFu));
                    xf[c * 8 + 5] = h4_f32((u16)(xv[c].z >> 16));
                    xf[c * 8 + 6] = h4_f32((u16)(xv[c].w & 0xFFFFu));
                    xf[c * 8 + 7] = h4_f32((u16)(xv[c].w >> 16));
                }
#pragma unroll
                for (int rt_i = 0; rt_i < RT; ++rt_i) {
                    if (!ok_arr[rt_i]) continue;
                    float d0 = h4_dot_u32_f8(q0[rt_i].x, xf + 0) + h4_dot_u32_f8(q0[rt_i].y, xf + 8)
                             + h4_dot_u32_f8(q0[rt_i].z, xf + 16) + h4_dot_u32_f8(q0[rt_i].w, xf + 24);
                    float d1 = h4_dot_u32_f8(q1[rt_i].x, xf + 0) + h4_dot_u32_f8(q1[rt_i].y, xf + 8)
                             + h4_dot_u32_f8(q1[rt_i].z, xf + 16) + h4_dot_u32_f8(q1[rt_i].w, xf + 24);
                    acc0[rt_i][b] = fmaf(s0[rt_i], d0, acc0[rt_i][b]);
                    acc1[rt_i][b] = fmaf(s1[rt_i], d1, acc1[rt_i][b]);
                }
            }
        }
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            if (!ok_arr[rt_i]) continue;
            const int r0 = r0_arr[rt_i], r1 = r1_arr[rt_i];
            for (int b = 0; b < batch; ++b) {
                float v0 = acc0[rt_i][b], v1 = acc1[rt_i][b];
                v0 += WB_SHFL_DOWN_W(v0, 2, 4);
                v0 += WB_SHFL_DOWN_W(v0, 1, 4);
                v1 += WB_SHFL_DOWN_W(v1, 2, 4);
                v1 += WB_SHFL_DOWN_W(v1, 1, 4);
                if (t == 0) {
                    if (split == 1) {
                        y_fp16[(size_t)b * rows + r0] = h4_f16(v0);
                        y_fp16[(size_t)b * rows + r1] = h4_f16(v1);
                    } else {
                        tmp[((size_t)part * batch + b) * rows + r0] = v0;
                        tmp[((size_t)part * batch + b) * rows + r1] = v1;
                    }
                }
            }
        }
    }
#endif
}

__global__ void h4_reduce_fp16_kernel(
    const float* __restrict__ tmp, u16* __restrict__ y, int rows, int batch, int split
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)rows * batch;
    if (i >= n) return;
    float v = 0.0f;
    for (int p = 0; p < split; ++p) v += tmp[(size_t)p * n + i];
    y[i] = h4_f16(v);
}

// Native Direct-BF16 H4 GEMV (ZERO BF16<->FP16 cast kernels, 1-shift BF16->F32, low-VGPR B=1 prefetch!)
template <int WARPS, int RT>
__global__ void __launch_bounds__(WARPS * 32)
h4_project_bf16_kernel(
    const uint4* __restrict__ q_tiled,
    const u16* __restrict__ scales,
    const u32* __restrict__ x_bf16x2,
    u16* __restrict__ y_bf16,
    float* __restrict__ tmp,
    int rows, int k, int batch, int split
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile_rows = 16 * WARPS * RT;
    const int row_blocks = (rows + tile_rows - 1) / tile_rows;
    const int tile = blockIdx.x % row_blocks;
    const int part = blockIdx.x / row_blocks;

    const int rt_base = (tile * WARPS + warp) * RT;
    const int k_pairs = k >> 1;
    const int groups = k >> 7;
    const int start = (groups * part) / split;
    const int end = (groups * (part + 1)) / split;
    if (start >= end) return;

    int r0_arr[RT], r1_arr[RT];
    bool ok_arr[RT];
#pragma unroll
    for (int rt_i = 0; rt_i < RT; ++rt_i) {
        r0_arr[rt_i] = (rt_base + rt_i) * 16 + g;
        r1_arr[rt_i] = r0_arr[rt_i] + 8;
        ok_arr[rt_i] = (r1_arr[rt_i] < rows);
    }

    if (batch == 1) {
        float acc0[RT], acc1[RT];
        uint4 qn0[RT], qn1[RT];
        float sn0[RT], sn1[RT];
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            acc0[rt_i] = 0.0f;
            acc1[rt_i] = 0.0f;
            if (ok_arr[rt_i]) {
                const size_t blk = (size_t)(rt_base + rt_i) * groups + start;
                qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + start]);
                sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + start]);
            }
        }
        for (int grp = start; grp < end; ++grp) {
            uint4 q0[RT], q1[RT];
            float s0[RT], s1[RT];
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                q0[rt_i] = qn0[rt_i]; q1[rt_i] = qn1[rt_i];
                s0[rt_i] = sn0[rt_i]; s1[rt_i] = sn1[rt_i];
            }
            if (grp + 1 < end) {
#pragma unroll
                for (int rt_i = 0; rt_i < RT; ++rt_i) {
                    if (ok_arr[rt_i]) {
                        const size_t blk = (size_t)(rt_base + rt_i) * groups + (grp + 1);
                        qn0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                        qn1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                        sn0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + (grp + 1)]);
                        sn1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + (grp + 1)]);
                    }
                }
            }
            const int x_off = ((grp << 7) + (t << 5)) >> 1;
            const u32* xp = x_bf16x2 + x_off;
            uint4 xv[4];
            xv[0] = *reinterpret_cast<const uint4*>(xp + 0);
            xv[1] = *reinterpret_cast<const uint4*>(xp + 4);
            xv[2] = *reinterpret_cast<const uint4*>(xp + 8);
            xv[3] = *reinterpret_cast<const uint4*>(xp + 12);
            float xf[32];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                xf[c * 8 + 0] = wb_bf16_u16_to_f32((u16)(xv[c].x & 0xFFFFu));
                xf[c * 8 + 1] = wb_bf16_u16_to_f32((u16)(xv[c].x >> 16));
                xf[c * 8 + 2] = wb_bf16_u16_to_f32((u16)(xv[c].y & 0xFFFFu));
                xf[c * 8 + 3] = wb_bf16_u16_to_f32((u16)(xv[c].y >> 16));
                xf[c * 8 + 4] = wb_bf16_u16_to_f32((u16)(xv[c].z & 0xFFFFu));
                xf[c * 8 + 5] = wb_bf16_u16_to_f32((u16)(xv[c].z >> 16));
                xf[c * 8 + 6] = wb_bf16_u16_to_f32((u16)(xv[c].w & 0xFFFFu));
                xf[c * 8 + 7] = wb_bf16_u16_to_f32((u16)(xv[c].w >> 16));
            }
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                if (!ok_arr[rt_i]) continue;
                float d0 = h4_dot_u32_f8(q0[rt_i].x, xf + 0) + h4_dot_u32_f8(q0[rt_i].y, xf + 8)
                         + h4_dot_u32_f8(q0[rt_i].z, xf + 16) + h4_dot_u32_f8(q0[rt_i].w, xf + 24);
                float d1 = h4_dot_u32_f8(q1[rt_i].x, xf + 0) + h4_dot_u32_f8(q1[rt_i].y, xf + 8)
                         + h4_dot_u32_f8(q1[rt_i].z, xf + 16) + h4_dot_u32_f8(q1[rt_i].w, xf + 24);
                acc0[rt_i] = fmaf(s0[rt_i], d0, acc0[rt_i]);
                acc1[rt_i] = fmaf(s1[rt_i], d1, acc1[rt_i]);
            }
        }
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            if (!ok_arr[rt_i]) continue;
            float v0 = acc0[rt_i], v1 = acc1[rt_i];
            v0 += WB_SHFL_DOWN_W(v0, 2, 4);
            v0 += WB_SHFL_DOWN_W(v0, 1, 4);
            v1 += WB_SHFL_DOWN_W(v1, 2, 4);
            v1 += WB_SHFL_DOWN_W(v1, 1, 4);
            if (t == 0) {
                const int r0 = r0_arr[rt_i], r1 = r1_arr[rt_i];
                if (split == 1) {
                    y_bf16[r0] = wb_f32_to_bf16_u16(v0);
                    y_bf16[r1] = wb_f32_to_bf16_u16(v1);
                } else {
                    tmp[(size_t)part * rows + r0] = v0;
                    tmp[(size_t)part * rows + r1] = v1;
                }
            }
        }
    } else {
        float acc0[RT][8];
        float acc1[RT][8];
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
#pragma unroll
            for (int b = 0; b < 8; ++b) { acc0[rt_i][b] = 0.0f; acc1[rt_i][b] = 0.0f; }
        }
        for (int grp = start; grp < end; ++grp) {
            uint4 q0[RT], q1[RT];
            float s0[RT], s1[RT];
#pragma unroll
            for (int rt_i = 0; rt_i < RT; ++rt_i) {
                if (ok_arr[rt_i]) {
                    const size_t blk = (size_t)(rt_base + rt_i) * groups + grp;
                    q0[rt_i] = q_tiled[(blk * 2 + 0) * 32 + lane];
                    q1[rt_i] = q_tiled[(blk * 2 + 1) * 32 + lane];
                    s0[rt_i] = h4_f32(scales[(size_t)r0_arr[rt_i] * groups + grp]);
                    s1[rt_i] = h4_f32(scales[(size_t)r1_arr[rt_i] * groups + grp]);
                }
            }
            const int x_off = ((grp << 7) + (t << 5)) >> 1;
            for (int b = 0; b < batch; ++b) {
                const u32* xp = x_bf16x2 + (size_t)b * k_pairs + x_off;
                uint4 xv[4];
                xv[0] = *reinterpret_cast<const uint4*>(xp + 0);
                xv[1] = *reinterpret_cast<const uint4*>(xp + 4);
                xv[2] = *reinterpret_cast<const uint4*>(xp + 8);
                xv[3] = *reinterpret_cast<const uint4*>(xp + 12);
                float xf[32];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    xf[c * 8 + 0] = wb_bf16_u16_to_f32((u16)(xv[c].x & 0xFFFFu));
                    xf[c * 8 + 1] = wb_bf16_u16_to_f32((u16)(xv[c].x >> 16));
                    xf[c * 8 + 2] = wb_bf16_u16_to_f32((u16)(xv[c].y & 0xFFFFu));
                    xf[c * 8 + 3] = wb_bf16_u16_to_f32((u16)(xv[c].y >> 16));
                    xf[c * 8 + 4] = wb_bf16_u16_to_f32((u16)(xv[c].z & 0xFFFFu));
                    xf[c * 8 + 5] = wb_bf16_u16_to_f32((u16)(xv[c].z >> 16));
                    xf[c * 8 + 6] = wb_bf16_u16_to_f32((u16)(xv[c].w & 0xFFFFu));
                    xf[c * 8 + 7] = wb_bf16_u16_to_f32((u16)(xv[c].w >> 16));
                }
#pragma unroll
                for (int rt_i = 0; rt_i < RT; ++rt_i) {
                    if (!ok_arr[rt_i]) continue;
                    float d0 = h4_dot_u32_f8(q0[rt_i].x, xf + 0) + h4_dot_u32_f8(q0[rt_i].y, xf + 8)
                             + h4_dot_u32_f8(q0[rt_i].z, xf + 16) + h4_dot_u32_f8(q0[rt_i].w, xf + 24);
                    float d1 = h4_dot_u32_f8(q1[rt_i].x, xf + 0) + h4_dot_u32_f8(q1[rt_i].y, xf + 8)
                             + h4_dot_u32_f8(q1[rt_i].z, xf + 16) + h4_dot_u32_f8(q1[rt_i].w, xf + 24);
                    acc0[rt_i][b] = fmaf(s0[rt_i], d0, acc0[rt_i][b]);
                    acc1[rt_i][b] = fmaf(s1[rt_i], d1, acc1[rt_i][b]);
                }
            }
        }
#pragma unroll
        for (int rt_i = 0; rt_i < RT; ++rt_i) {
            if (!ok_arr[rt_i]) continue;
            const int r0 = r0_arr[rt_i], r1 = r1_arr[rt_i];
            for (int b = 0; b < batch; ++b) {
                float v0 = acc0[rt_i][b], v1 = acc1[rt_i][b];
                v0 += WB_SHFL_DOWN_W(v0, 2, 4);
                v0 += WB_SHFL_DOWN_W(v0, 1, 4);
                v1 += WB_SHFL_DOWN_W(v1, 2, 4);
                v1 += WB_SHFL_DOWN_W(v1, 1, 4);
                if (t == 0) {
                    if (split == 1) {
                        y_bf16[(size_t)b * rows + r0] = wb_f32_to_bf16_u16(v0);
                        y_bf16[(size_t)b * rows + r1] = wb_f32_to_bf16_u16(v1);
                    } else {
                        tmp[((size_t)part * batch + b) * rows + r0] = v0;
                        tmp[((size_t)part * batch + b) * rows + r1] = v1;
                    }
                }
            }
        }
    }
}

__global__ void h4_reduce_bf16_kernel(
    const float* __restrict__ tmp, u16* __restrict__ y, int rows, int batch, int split
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)rows * batch;
    if (i >= n) return;
    float v = 0.0f;
    for (int p = 0; p < split; ++p) v += tmp[(size_t)p * n + i];
    y[i] = wb_f32_to_bf16_u16(v);
}

// Fast decode from coalesced tiled INT4 -> row-major FP16 for cuBLAS prefill (zero LUT!)
__global__ void h4_decode_from_tiled_fp16_kernel(
    const uint4* __restrict__ q_tiled,
    const u16* __restrict__ scales,
    u32* __restrict__ out_fp16x2,
    int rows, int k
) {
    const int groups = k >> 7;
    const int r_tiles = rows >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = r_tiles * groups * 32;
    if (tid >= total) return;
    const int lane = tid & 31;
    const int blk = tid >> 5;
    const int grp = blk % groups;
    const int rt = blk / groups;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_pairs = k >> 1;
    const int c_pair_base = ((grp << 7) + (t << 5)) >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r = rt * 16 + half * 8 + g;
        const uint4 qv = q_tiled[((size_t)blk * 2 + half) * 32 + lane];
        const u16 sh = scales[(size_t)r * groups + grp];
        const u32 sh2 = (u32)sh | ((u32)sh << 16);
        u32* dst = out_fp16x2 + (size_t)r * k_pairs + c_pair_base;
        const u32 ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            u32 p0 = dequant_pair_s0(ws[wi]);
            u32 p1 = dequant_pair_shift(ws[wi], 4);
            u32 p2 = dequant_pair_shift(ws[wi], 8);
            u32 p3 = dequant_pair_shift(ws[wi], 12);
            dst[wi * 4 + 0] = wb_f16x2_mul(p0, sh2);
            dst[wi * 4 + 1] = wb_f16x2_mul(p1, sh2);
            dst[wi * 4 + 2] = wb_f16x2_mul(p2, sh2);
            dst[wi * 4 + 3] = wb_f16x2_mul(p3, sh2);
        }
    }
}

// Direct zero-copy tiled INT4 -> row-major BF16 unpack for BF16 DiTs (saves 141MB VRAM + 2x bandwidth!)
__global__ void h4_decode_from_tiled_bf16_kernel(
    const uint4* __restrict__ q_tiled,
    const u16* __restrict__ scales,
    wb_bf162* __restrict__ out_bf16x2,
    int rows, int k
) {
    const int groups = k >> 7;
    const int r_tiles = rows >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = r_tiles * groups * 32;
    if (tid >= total) return;
    const int lane = tid & 31;
    const int blk = tid >> 5;
    const int grp = blk % groups;
    const int rt = blk / groups;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_pairs = k >> 1;
    const int c_pair_base = ((grp << 7) + (t << 5)) >> 1;

    for (int half = 0; half < 2; ++half) {
        const int r = rt * 16 + half * 8 + g;
        const uint4 qv = q_tiled[((size_t)blk * 2 + half) * 32 + lane];
        const float sf = h4_f32(scales[(size_t)r * groups + grp]);
        wb_bf162* dst = out_bf16x2 + (size_t)r * k_pairs + c_pair_base;
        const u32 ws[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const u32 w = ws[wi];
            #pragma unroll
            for (int pi = 0; pi < 4; ++pi) {
                const int sh = pi * 4;
                const float a = (float)((int)((w >> sh) & 15u) - 8) * sf;
                const float b = (float)((int)((w >> (sh + 16)) & 15u) - 8) * sf;
                dst[wi * 4 + pi] = wb_f32x2_to_bf162(a, b);
            }
        }
    }
}

// Ultra-fast row lookup for 4-bit G128 embed_tokens (row-major packed uint8[vocab, k/2], 2 nibbles/byte)
__global__ void h4_embed_fp16_kernel(
    const u8* __restrict__ q_raw,
    const u16* __restrict__ scales,
    const int64_t* __restrict__ ids,
    u32* __restrict__ out_fp16x2,
    int n_tok, int k, int vocab_size
) {
    const int pairs = k >> 1;
    const int groups = k >> 7;
    const int tok_i = blockIdx.x;
    if (tok_i >= n_tok) return;
    int64_t r = ids[tok_i];
    if (r < 0 || r >= vocab_size) r = 0;
    const u8* src = q_raw + (size_t)r * pairs;
    const u16* sc = scales + (size_t)r * groups;
    u32* dst = out_fp16x2 + (size_t)tok_i * pairs;
    for (int j = threadIdx.x; j < pairs; j += blockDim.x) {
        const u8 b = src[j];
        const float s = h4_f32(sc[j >> 6]);
        float a = ((int)(b & 15u) - 8) * s;
        float c = ((int)(b >> 4) - 8) * s;
        u32 h = wb_f32x2_to_f16x2(a, c);
        dst[j] = h;
    }
}

// WarpBit v0.9 Cone-Decentered Q4 Embedding Lookup (absorbs L2-D1-001 Anisotropic Cone Decentering):
// Restores global mean vector `mu_fp16` [k] in registers with ZERO extra kernel launch & ~5-7 KB VRAM!
__global__ void h4_embed_decentered_fp16_kernel(
    const u8* __restrict__ q_raw,
    const u16* __restrict__ scales,
    const u16* __restrict__ mu_fp16,
    const int64_t* __restrict__ ids,
    u32* __restrict__ out_fp16x2,
    int n_tok, int k, int vocab_size
) {
    const int pairs = k >> 1;
    const int groups = k >> 7;
    const int tok_i = blockIdx.x;
    if (tok_i >= n_tok) return;
    int64_t r = ids[tok_i];
    if (r < 0 || r >= vocab_size) r = 0;
    const u8* src = q_raw + (size_t)r * pairs;
    const u16* sc = scales + (size_t)r * groups;
    u32* dst = out_fp16x2 + (size_t)tok_i * pairs;
    for (int j = threadIdx.x; j < pairs; j += blockDim.x) {
        const u8 b = src[j];
        const float s = h4_f32(sc[j >> 6]);
        float a = ((int)(b & 15u) - 8) * s + h4_f32(mu_fp16[j * 2 + 0]);
        float c = ((int)(b >> 4) - 8) * s + h4_f32(mu_fp16[j * 2 + 1]);
        dst[j] = wb_f32x2_to_f16x2(a, c);
    }
}

// Ultra-fast B=1 native BF16 GEMV (replaces slow rocBLAS/cuBLAS small-M skinny GEMMs like MoE router 256x3072,
// GDN in_proj_a/b 64x3072, shared_expert_gate 1x3072 — 20x-55x faster than rocBLAS MT128x32x16 on AMD RDNA 3!)
// 1 warp (32 lanes) per output row, vectorized uint4 (8 BF16/lane = 256 BF16/step) coalesced loads!
__global__ void h4_bf16_gemv_b1_kernel(
    const u16* __restrict__ w_bf16,   // [rows, k]
    const u16* __restrict__ x_bf16,   // [k]
    const u16* __restrict__ bias_bf16,// [rows] or nullptr
    u16* __restrict__ y_bf16,         // [rows]
    int rows, int k
) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const u16* w_row = w_bf16 + (size_t)row * (size_t)k;
    float acc = 0.0f;
    const int k8 = k >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    for (int i = lane; i < k8; i += 32) {
        const uint4 w = wv[i];
        const uint4 x = xv[i];
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.x & 0xFFFFu)), wb_bf16_u16_to_f32((u16)(x.x & 0xFFFFu)), acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.x >> 16)),     wb_bf16_u16_to_f32((u16)(x.x >> 16)),     acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.y & 0xFFFFu)), wb_bf16_u16_to_f32((u16)(x.y & 0xFFFFu)), acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.y >> 16)),     wb_bf16_u16_to_f32((u16)(x.y >> 16)),     acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.z & 0xFFFFu)), wb_bf16_u16_to_f32((u16)(x.z & 0xFFFFu)), acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.z >> 16)),     wb_bf16_u16_to_f32((u16)(x.z >> 16)),     acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.w & 0xFFFFu)), wb_bf16_u16_to_f32((u16)(x.w & 0xFFFFu)), acc);
        acc = fmaf(wb_bf16_u16_to_f32((u16)(w.w >> 16)),     wb_bf16_u16_to_f32((u16)(x.w >> 16)),     acc);
    }
    for (int col = (k8 << 3) + lane; col < k; col += 32) {
        acc = fmaf(wb_bf16_u16_to_f32(w_row[col]), wb_bf16_u16_to_f32(x_bf16[col]), acc);
    }
    acc += WB_SHFL_DOWN_32(acc, 16);
    acc += WB_SHFL_DOWN_32(acc, 8);
    acc += WB_SHFL_DOWN_32(acc, 4);
    acc += WB_SHFL_DOWN_32(acc, 2);
    acc += WB_SHFL_DOWN_32(acc, 1);
    if (lane == 0) {
        if (bias_bf16 != nullptr) acc += wb_bf16_u16_to_f32(bias_bf16[row]);
        y_bf16[row] = wb_f32_to_bf16_u16(acc);
    }
}

// =============================================================================
// Online Flash-Decode GQA B=1 Kernel (ZERO repeat_kv, ZERO 4D mask, ZERO CPU sync,
// 100% CUDA-Graph capturable! Reads cur_pos directly from GPU memory!)
// Supports head_dim up to 512 (e.g., 128 Qwen/Llama, 256/512 Gemma-4), full & sliding window.
// Layout: q [n_q, hd], k_cache/v_cache [n_kv, max_len, hd], out [n_q, hd].
// =============================================================================
template <bool IS_BF16>
__global__ void gqa_decode_b1_kernel(
    const u16* __restrict__ q,            // [n_q, head_dim]
    const u16* __restrict__ k_cache,      // [n_kv, max_len, head_dim]
    const u16* __restrict__ v_cache,      // [n_kv, max_len, head_dim]
    const int64_t* __restrict__ cur_pos_p,// [1] on GPU (inclusive index of current token)
    u16* __restrict__ out,                // [n_q, head_dim]
    int n_q, int n_kv, int max_len, int head_dim, int sliding_window, float scale
) {
    const int qh = blockIdx.x;
    if (qh >= n_q) return;
    const int kvh = qh / (n_q / n_kv);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[512];
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float sm_acc[8 * 512];

    const u16* q_ptr = q + (size_t)qh * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        s_q[d] = IS_BF16 ? wb_bf16_u16_to_f32(q_ptr[d]) : h4_f32(q_ptr[d]);
    }
    __syncthreads();

    const int cur_pos = (int)cur_pos_p[0];
    const int t_end = (cur_pos + 1 <= max_len) ? (cur_pos + 1) : max_len;
    const int t_start = (sliding_window > 0 && t_end > sliding_window) ? (t_end - sliding_window) : 0;

    const u16* k_head = k_cache + (size_t)kvh * max_len * head_dim;
    const u16* v_head = v_cache + (size_t)kvh * max_len * head_dim;

    float w_max = -1e30f;
    float w_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    const int n_chunks = (head_dim + 31) >> 5;

    for (int t = t_start + warp; t < t_end; t += 8) {
        const u16* kt = k_head + (size_t)t * head_dim;
        const u16* vt = v_head + (size_t)t * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < n_chunks; ++i) {
            const int d = lane + (i << 5);
            if (d < head_dim) {
                float kv = IS_BF16 ? wb_bf16_u16_to_f32(kt[d]) : h4_f32(kt[d]);
                dot = fmaf(s_q[d], kv, dot);
            }
        }
        dot += WB_SHFL_XOR_32(dot, 16);
        dot += WB_SHFL_XOR_32(dot, 8);
        dot += WB_SHFL_XOR_32(dot, 4);
        dot += WB_SHFL_XOR_32(dot, 2);
        dot += WB_SHFL_XOR_32(dot, 1);
        const float score = dot * scale;

        const float new_max = fmaxf(w_max, score);
        const float alpha = (w_sum > 0.0f) ? expf(w_max - new_max) : 0.0f;
        const float beta = expf(score - new_max);
        w_sum = w_sum * alpha + beta;
        w_max = new_max;

        for (int i = 0; i < n_chunks; ++i) {
            const int d = lane + (i << 5);
            if (d < head_dim) {
                float vv = IS_BF16 ? wb_bf16_u16_to_f32(vt[d]) : h4_f32(vt[d]);
                acc[i] = fmaf(beta, vv, acc[i] * alpha);
            }
        }
    }

    if (lane == 0) {
        sm_max[warp] = w_max;
        sm_sum[warp] = w_sum;
    }
    for (int i = 0; i < n_chunks; ++i) {
        const int d = lane + (i << 5);
        if (d < head_dim) sm_acc[warp * 512 + d] = acc[i];
    }
    __syncthreads();

    float g_max = sm_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) g_max = fmaxf(g_max, sm_max[w]);

    float g_sum = 0.0f;
    float w_scale[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float sc = (sm_sum[w] > 0.0f) ? expf(sm_max[w] - g_max) : 0.0f;
        w_scale[w] = sc;
        g_sum += sm_sum[w] * sc;
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    u16* out_ptr = out + (size_t)qh * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            v = fmaf(sm_acc[w * 512 + d], w_scale[w], v);
        }
        v *= inv_sum;
        out_ptr[d] = IS_BF16 ? wb_f32_to_bf16_u16(v) : h4_f16(v);
    }
}

// =============================================================================
// Ultra-Fast B=1 Fused Elementwise / Norm / RoPE Kernels for 64-Layer CUDA Graphs
// =============================================================================
__global__ void rmsnorm_fp16_kernel(
    const u16* __restrict__ x, const u16* __restrict__ w, u16* __restrict__ out, int k, float eps
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float s = 0.0f;
    for (int i = tid; i < k; i += 256) {
        float v = h4_f32(x[i]);
        s = fmaf(v, v, s);
    }
    s += WB_SHFL_XOR_32(s, 16);
    s += WB_SHFL_XOR_32(s, 8);
    s += WB_SHFL_XOR_32(s, 4);
    s += WB_SHFL_XOR_32(s, 2);
    s += WB_SHFL_XOR_32(s, 1);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = sm[tid];
    tot += WB_SHFL_XOR_32(tot, 4);
    tot += WB_SHFL_XOR_32(tot, 2);
    tot += WB_SHFL_XOR_32(tot, 1);
    if (tid == 0) sm[0] = rsqrtf(tot / (float)k + eps);
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < k; i += 256) {
        out[i] = h4_f16(h4_f32(x[i]) * inv * h4_f32(w[i]));
    }
}

__global__ void residual_rmsnorm_fp16_kernel(
    u16* __restrict__ h, const u16* __restrict__ delta, const u16* __restrict__ w, u16* __restrict__ out, int k, float eps
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    float s = 0.0f;
    for (int i = tid; i < k; i += 256) {
        float v = h4_f32(h[i]) + h4_f32(delta[i]);
        h[i] = h4_f16(v);
        s = fmaf(v, v, s);
    }
    s += WB_SHFL_XOR_32(s, 16);
    s += WB_SHFL_XOR_32(s, 8);
    s += WB_SHFL_XOR_32(s, 4);
    s += WB_SHFL_XOR_32(s, 2);
    s += WB_SHFL_XOR_32(s, 1);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = sm[tid];
    tot += WB_SHFL_XOR_32(tot, 4);
    tot += WB_SHFL_XOR_32(tot, 2);
    tot += WB_SHFL_XOR_32(tot, 1);
    if (tid == 0) sm[0] = rsqrtf(tot / (float)k + eps);
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < k; i += 256) {
        out[i] = h4_f16(h4_f32(h[i]) * inv * h4_f32(w[i]));
    }
}

__global__ void swiglu_fp16_kernel(const u16* __restrict__ gu, u16* __restrict__ out, int inter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inter) return;
    const float g = h4_f32(gu[idx]);
    const float u = h4_f32(gu[inter + idx]);
    out[idx] = h4_f16((g / (1.0f + expf(-g))) * u);
}

__global__ void qkv_bias_rope_kv_write_fp16_kernel(
    const u16* __restrict__ qkv, const u16* __restrict__ qkv_bias,
    const u16* __restrict__ cos_table, const u16* __restrict__ sin_table,
    const int64_t* __restrict__ cur_pos_p,
    u16* __restrict__ q_out, u16* __restrict__ k_cache, u16* __restrict__ v_cache,
    int n_q, int n_kv, int max_len, int hd
) {
    const int half = hd >> 1;
    const int d = threadIdx.x;
    if (d >= half) return;
    const int pos = (int)cur_pos_p[0];
    const int b = blockIdx.x;
    const int q_dim = n_q * hd;
    const int kv_dim = n_kv * hd;
    if (b < n_q) {
        const int base = b * hd;
        const float x0 = h4_f32(qkv[base + d]) + (qkv_bias ? h4_f32(qkv_bias[base + d]) : 0.0f);
        const float x1 = h4_f32(qkv[base + d + half]) + (qkv_bias ? h4_f32(qkv_bias[base + d + half]) : 0.0f);
        const float c0 = h4_f32(cos_table[(size_t)pos * hd + d]);
        const float s0 = h4_f32(sin_table[(size_t)pos * hd + d]);
        const float c1 = h4_f32(cos_table[(size_t)pos * hd + d + half]);
        const float s1 = h4_f32(sin_table[(size_t)pos * hd + d + half]);
        q_out[base + d] = h4_f16(x0 * c0 - x1 * s0);
        q_out[base + d + half] = h4_f16(x1 * c1 + x0 * s1);
    } else if (b < n_q + n_kv) {
        const int kh = b - n_q;
        const int base = q_dim + kh * hd;
        const float x0 = h4_f32(qkv[base + d]) + (qkv_bias ? h4_f32(qkv_bias[base + d]) : 0.0f);
        const float x1 = h4_f32(qkv[base + d + half]) + (qkv_bias ? h4_f32(qkv_bias[base + d + half]) : 0.0f);
        const float c0 = h4_f32(cos_table[(size_t)pos * hd + d]);
        const float s0 = h4_f32(sin_table[(size_t)pos * hd + d]);
        const float c1 = h4_f32(cos_table[(size_t)pos * hd + d + half]);
        const float s1 = h4_f32(sin_table[(size_t)pos * hd + d + half]);
        const size_t dst = ((size_t)kh * max_len + (size_t)pos) * hd;
        k_cache[dst + d] = h4_f16(x0 * c0 - x1 * s0);
        k_cache[dst + d + half] = h4_f16(x1 * c1 + x0 * s1);
    } else {
        const int vh = b - n_q - n_kv;
        const int base = q_dim + kv_dim + vh * hd;
        const float v0 = h4_f32(qkv[base + d]) + (qkv_bias ? h4_f32(qkv_bias[base + d]) : 0.0f);
        const float v1 = h4_f32(qkv[base + d + half]) + (qkv_bias ? h4_f32(qkv_bias[base + d + half]) : 0.0f);
        const size_t dst = ((size_t)vh * max_len + (size_t)pos) * hd;
        v_cache[dst + d] = h4_f16(v0);
        v_cache[dst + d + half] = h4_f16(v1);
    }
}

extern "C" {

void launch_h4_fwht128_fp16(const u16* x_in, u16* x_out, int n_rows, int k, void* stream_ptr) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_fwht128_fp16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(x_in, x_out, total_blocks);
}

void launch_h4_f2chirp128_fp16(const u16* x_in, u16* x_out, int n_rows, int k, void* stream_ptr) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_f2chirp128_fp16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(x_in, x_out, total_blocks);
}

void launch_h4_f2chirp128_bf16(const wb_bf16* x_in, wb_bf16* x_out, int n_rows, int k, void* stream_ptr) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_f2chirp128_bf16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(x_in, x_out, total_blocks);
}

void launch_h4_randh128_fp16(const u16* x_in, u16* x_out, int n_rows, int k, void* stream_ptr) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_randh128_fp16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(x_in, x_out, total_blocks);
}

void launch_h4_randh128_bf16(const wb_bf16* x_in, wb_bf16* x_out, int n_rows, int k, void* stream_ptr) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_randh128_bf16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(x_in, x_out, total_blocks);
}

void launch_h4_randh128_keyed_fp16(
    const u16* x_in, u16* x_out, int n_rows, int k,
    u32 m0, u32 m1, u32 m2, u32 m3, void* stream_ptr
) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_randh128_keyed_fp16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
        x_in, x_out, total_blocks, m0, m1, m2, m3
    );
}

void launch_h4_randh128_keyed_bf16(
    const wb_bf16* x_in, wb_bf16* x_out, int n_rows, int k,
    u32 m0, u32 m1, u32 m2, u32 m3, void* stream_ptr
) {
    const int total_blocks = n_rows * (k >> 7);
    if (total_blocks <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = 4;
    h4_randh128_keyed_bf16_kernel<<<(total_blocks + warps_per_blk - 1) / warps_per_blk, warps_per_blk * 32, 0, stream>>>(
        x_in, x_out, total_blocks, m0, m1, m2, m3
    );
}

void launch_h4_pack_tiled(const int8_t* q_in, uint4* q_tiled, int rows, int k, void* stream_ptr) {
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int total = (rows >> 4) * (k >> 7) * 32;
    h4_pack_tiled_kernel<<<(total + 255) / 256, 256, 0, stream>>>(q_in, q_tiled, rows, k);
}

void launch_h4_project_fp16(
    const uint4* q_tiled, const u16* s, const u16* x, u16* y, float* tmp,
    int rows, int k, int batch, int split, int warps, int rt, void* stream_ptr
) {
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int tile_rows = 16 * warps * rt;
    const int row_blocks = (rows + tile_rows - 1) / tile_rows;
    const int grid = row_blocks * split;
    const int block = warps * 32;
    const u32* x32 = reinterpret_cast<const u32*>(x);
    if (rt == 2) {
        if (warps == 8) h4_project_fp16_kernel<8, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
        else if (warps == 4) h4_project_fp16_kernel<4, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
        else h4_project_fp16_kernel<2, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
    } else {
        if (warps == 8) h4_project_fp16_kernel<8, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
        else if (warps == 4) h4_project_fp16_kernel<4, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
        else h4_project_fp16_kernel<2, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y, tmp, rows, k, batch, split);
    }
    if (split > 1) {
        const size_t n = (size_t)rows * batch;
        h4_reduce_fp16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(tmp, y, rows, batch, split);
    }
}

void launch_h4_project_bf16(
    const uint4* q_tiled, const u16* s, const u16* x_bf16, u16* y_bf16, float* tmp,
    int rows, int k, int batch, int split, int warps, int rt, void* stream_ptr
) {
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int tile_rows = 16 * warps * rt;
    const int row_blocks = (rows + tile_rows - 1) / tile_rows;
    const int grid = row_blocks * split;
    const int block = warps * 32;
    const u32* x32 = reinterpret_cast<const u32*>(x_bf16);
    if (rt == 2) {
        if (warps == 8) h4_project_bf16_kernel<8, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
        else if (warps == 4) h4_project_bf16_kernel<4, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
        else h4_project_bf16_kernel<2, 2><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
    } else {
        if (warps == 8) h4_project_bf16_kernel<8, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
        else if (warps == 4) h4_project_bf16_kernel<4, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
        else h4_project_bf16_kernel<2, 1><<<grid, block, 0, stream>>>(q_tiled, s, x32, y_bf16, tmp, rows, k, batch, split);
    }
    if (split > 1) {
        const size_t n = (size_t)rows * batch;
        h4_reduce_bf16_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(tmp, y_bf16, rows, batch, split);
    }
}

void launch_h4_decode_from_tiled_fp16(
    const uint4* q_tiled, const u16* s, u32* out_fp16x2, int rows, int k, void* stream_ptr
) {
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int total = (rows >> 4) * (k >> 7) * 32;
    h4_decode_from_tiled_fp16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(q_tiled, s, out_fp16x2, rows, k);
}

void launch_h4_decode_from_tiled_bf16(
    const uint4* q_tiled, const u16* s, wb_bf162* out_bf16x2, int rows, int k, void* stream_ptr
) {
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int total = (rows >> 4) * (k >> 7) * 32;
    h4_decode_from_tiled_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(q_tiled, s, out_bf16x2, rows, k);
}

void launch_h4_embed_fp16(
    const u8* q_raw, const u16* s, const int64_t* ids, u32* out_fp16x2,
    int n_tok, int k, int vocab_size, void* stream_ptr
) {
    if (n_tok <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    h4_embed_fp16_kernel<<<n_tok, 256, 0, stream>>>(q_raw, s, ids, out_fp16x2, n_tok, k, vocab_size);
}

void launch_h4_embed_decentered_fp16(
    const u8* q_raw, const u16* s, const u16* mu_fp16, const int64_t* ids, u32* out_fp16x2,
    int n_tok, int k, int vocab_size, void* stream_ptr
) {
    if (n_tok <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    h4_embed_decentered_fp16_kernel<<<n_tok, 256, 0, stream>>>(q_raw, s, mu_fp16, ids, out_fp16x2, n_tok, k, vocab_size);
}

void launch_bf16_gemv_b1(
    const u16* w_bf16, const u16* x_bf16, const u16* bias_bf16, u16* y_bf16,
    int rows, int k, void* stream_ptr
) {
    if (rows <= 0 || k <= 0) return;
    wb_stream_t stream = (wb_stream_t)stream_ptr;
    const int warps_per_blk = (rows >= 8) ? 4 : 1;
    const int grid = (rows + warps_per_blk - 1) / warps_per_blk;
    h4_bf16_gemv_b1_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(w_bf16, x_bf16, bias_bf16, y_bf16, rows, k);
}

void launch_gqa_decode_b1_bf16(
    const u16* q, const u16* k_cache, const u16* v_cache, const int64_t* cur_pos_p, u16* out,
    int n_q, int n_kv, int max_len, int head_dim, int sliding_window, float scale, void* stream_ptr
) {
    if (n_q <= 0 || head_dim <= 0) return;
    gqa_decode_b1_kernel<true><<<n_q, 256, 0, (wb_stream_t)stream_ptr>>>(
        q, k_cache, v_cache, cur_pos_p, out, n_q, n_kv, max_len, head_dim, sliding_window, scale
    );
}

void launch_gqa_decode_b1_fp16(
    const u16* q, const u16* k_cache, const u16* v_cache, const int64_t* cur_pos_p, u16* out,
    int n_q, int n_kv, int max_len, int head_dim, int sliding_window, float scale, void* stream_ptr
) {
    if (n_q <= 0 || head_dim <= 0) return;
    gqa_decode_b1_kernel<false><<<n_q, 256, 0, (wb_stream_t)stream_ptr>>>(
        q, k_cache, v_cache, cur_pos_p, out, n_q, n_kv, max_len, head_dim, sliding_window, scale
    );
}

void launch_rmsnorm_fp16(const u16* x, const u16* w, u16* out, int k, float eps, void* stream_ptr) {
    rmsnorm_fp16_kernel<<<1, 256, 0, (wb_stream_t)stream_ptr>>>(x, w, out, k, eps);
}

void launch_residual_rmsnorm_fp16(u16* h, const u16* delta, const u16* w, u16* out, int k, float eps, void* stream_ptr) {
    residual_rmsnorm_fp16_kernel<<<1, 256, 0, (wb_stream_t)stream_ptr>>>(h, delta, w, out, k, eps);
}

void launch_swiglu_fp16(const u16* gu, u16* out, int inter, void* stream_ptr) {
    swiglu_fp16_kernel<<<(inter + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(gu, out, inter);
}

void launch_qkv_bias_rope_kv_write_fp16(
    const u16* qkv, const u16* qkv_bias, const u16* cos_table, const u16* sin_table,
    const int64_t* cur_pos_p, u16* q_out, u16* k_cache, u16* v_cache,
    int n_q, int n_kv, int max_len, int hd, void* stream_ptr
) {
    qkv_bias_rope_kv_write_fp16_kernel<<<n_q + 2 * n_kv, hd >> 1, 0, (wb_stream_t)stream_ptr>>>(
        qkv, qkv_bias, cos_table, sin_table, cur_pos_p, q_out, k_cache, v_cache, n_q, n_kv, max_len, hd
    );
}

}

// =============================================================================
// Fused GPU Repetition-Penalty + Argmax + Seen-Mask Update (FP16 & BF16)
// Eliminates 5 PyTorch ops + host->device scalar copies on every B=1 decode step!
// Uses 2-stage reduction (64 blocks x 256 threads -> 1 block x 64 threads) for
// full HBM bandwidth on 152K-262K vocabularies (~15 us total on RTX 3060).
// =============================================================================
template <bool IS_BF16>
__global__ void rep_penalty_argmax_stage1_kernel(
    const u16* __restrict__ logits,
    const uint8_t* __restrict__ seen_mask,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int vocab_size,
    float rep_penalty,
    float inv_rep_penalty
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int stride = gridDim.x * blockDim.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    for (; idx < vocab_size; idx += stride) {
        u16 raw = logits[idx];
        float v = IS_BF16 ? wb_bf16_u16_to_f32(raw) : wb_f16_to_f32(raw);
        if (seen_mask && seen_mask[idx]) {
            v = (v < 0.0f) ? (v * rep_penalty) : (v * inv_rep_penalty);
        }
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }

    // Sub-warp 32-lane reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = WB_SHFL_DOWN_32(best_v, offset);
        int32_t oi = WB_SHFL_DOWN_32(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float ov = WB_SHFL_DOWN_W(wv, offset, 8);
            int32_t oi = WB_SHFL_DOWN_W(wi, offset, 8);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            block_vals[blockIdx.x] = wv;
            block_idxs[blockIdx.x] = wi;
        }
    }
}

__global__ void rep_penalty_argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    uint8_t* __restrict__ seen_mask,
    int64_t* __restrict__ out_tok,
    int64_t* __restrict__ cur_pos,
    int n_blocks
) {
    __shared__ float s_val[2];
    __shared__ int32_t s_idx[2];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float v = (tid < n_blocks) ? block_vals[tid] : -3.402823466e+38f;
    int32_t i = (tid < n_blocks) ? block_idxs[tid] : 0;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = WB_SHFL_DOWN_32(v, offset);
        int32_t oi = WB_SHFL_DOWN_32(i, offset);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = v;
        s_idx[wid] = i;
    }
    __syncthreads();

    if (tid == 0) {
        float best_v = s_val[0];
        int32_t best_i = s_idx[0];
        if (s_val[1] > best_v || (s_val[1] == best_v && s_idx[1] < best_i)) {
            best_v = s_val[1];
            best_i = s_idx[1];
        }
        if (seen_mask && best_i >= 0) {
            seen_mask[best_i] = 1;
        }
        out_tok[0] = (int64_t)best_i;
        if (cur_pos) {
            cur_pos[0] += 1;
        }
    }
}

extern "C" {

void launch_rep_penalty_argmax_fp16(
    const u16* logits, uint8_t* seen_mask, float* tmp_buf,
    int64_t* out_tok, int64_t* cur_pos,
    int vocab_size, float rep_penalty, void* stream_ptr
) {
    const int n_blocks = 64;
    float* b_vals = tmp_buf;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(tmp_buf + n_blocks);
    float inv_rp = (rep_penalty > 0.0f) ? (1.0f / rep_penalty) : 1.0f;
    rep_penalty_argmax_stage1_kernel<false><<<n_blocks, 256, 0, (wb_stream_t)stream_ptr>>>(
        logits, seen_mask, b_vals, b_idxs, vocab_size, rep_penalty, inv_rp
    );
    rep_penalty_argmax_stage2_kernel<<<1, 64, 0, (wb_stream_t)stream_ptr>>>(
        b_vals, b_idxs, seen_mask, out_tok, cur_pos, n_blocks
    );
}

void launch_rep_penalty_argmax_bf16(
    const u16* logits, uint8_t* seen_mask, float* tmp_buf,
    int64_t* out_tok, int64_t* cur_pos,
    int vocab_size, float rep_penalty, void* stream_ptr
) {
    const int n_blocks = 64;
    float* b_vals = tmp_buf;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(tmp_buf + n_blocks);
    float inv_rp = (rep_penalty > 0.0f) ? (1.0f / rep_penalty) : 1.0f;
    rep_penalty_argmax_stage1_kernel<true><<<n_blocks, 256, 0, (wb_stream_t)stream_ptr>>>(
        logits, seen_mask, b_vals, b_idxs, vocab_size, rep_penalty, inv_rp
    );
    rep_penalty_argmax_stage2_kernel<<<1, 64, 0, (wb_stream_t)stream_ptr>>>(
        b_vals, b_idxs, seen_mask, out_tok, cur_pos, n_blocks
    );
}

}
