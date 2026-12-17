// =============================================================================
// WarpBit v0.7 — Open-Source Portable Consumer CUDA / AMD HIP Multi-GPU EP MoE Kernel
//
// Targets:
//   - NVIDIA Consumer & Workstation GPUs (RTX 20/30/40/50, A100/H100 via nvcc)
//   - AMD Consumer & Workstation GPUs (RX 7900 / W7900D / MI200/300 via hipcc)
//
// Engineering Features (100% CUDA-Graph & HIP-Graph Safe, Zero Re-quantization):
//   1. Standalone Pre-Rotation (`launch_wb_randh128_u16_to_f16`): rotates x ONCE
//      per layer instead of repeating FWHT-128 inside every expert block.
//   2. Zero Warp/Wave Tail-Waste Lane Allocation:
//      - Dynamically picks L_GU=8 (divides ng_h=32, 40 cleanly -> 0% idle lanes)
//      - Dynamically picks L_DN=8 (ng_i=16) or L_DN=2 (ng_i=18 -> 0% idle lanes)
//   3. Static-Grid Expert-Parallel Token Grouping (`local_ids < 0` instant exit):
//      - Uniform shared-memory token pointers cut VGPR pressure & boost occupancy.
//      - Multi-token T_TILE=4/8 reuses compressed weight & edge_u32 reads across
//        co-routed tokens (benefits high-concurrency serving & MTP K=4..8 verify).
//   4. Fused mHC Post-Mix (`launch_wb_mhc_post_bf16`): replaces 6 PyTorch ops with 1.
//   5. Strict Error Reporting: every extern "C" entrypoint returns cuda/hipError_t.
// =============================================================================

#include "warpbit_compat.h"

#if WARPBIT_HIP
  #define WB_GET_LAST_ERR() ((int)hipGetLastError())
#else
  #define WB_GET_LAST_ERR() ((int)cudaGetLastError())
#endif

__device__ __forceinline__ float wb_v7_rand_sign128(int idx) {
    constexpr uint32_t M0 = 0x5e014053u;
    constexpr uint32_t M1 = 0x26d1fb64u;
    constexpr uint32_t M2 = 0x29f5f284u;
    constexpr uint32_t M3 = 0x86e7ad3au;
    int w = idx >> 5;
    uint32_t word = (w == 0) ? M0 : ((w == 1) ? M1 : ((w == 2) ? M2 : M3));
    return ((word >> (idx & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void wb_fwht128_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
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

// =============================================================================
// 1. Standalone RandSign-H128 Pre-Rotation Kernel (BF16/FP16 -> FP16)
// =============================================================================
template <bool IS_BF16, bool MASKED>
__global__ __launch_bounds__(256)
void wb_randh128_u16_to_f16_kernel(
    const uint16_t* __restrict__ x_in,
    const int64_t* __restrict__ local_ids,
    half* __restrict__ y_out,
    int rows, int n_groups
) {
    int sw_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_lin = blockIdx.x * 8 + sw_id;
    int total_g = rows * n_groups;
    if (g_lin >= total_g) return;
    int row = g_lin / n_groups;
    if constexpr (MASKED) {
        if (local_ids[row] < 0) return;
    }
    int g = g_lin - row * n_groups;
    int i0 = lane << 2;
    size_t base = ((size_t)row * n_groups + g) * 128 + i0;
    constexpr float INV_SQRT128 = 0.08838834764831845f;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_in + base);
    float v0, v1, v2, v3;
    if constexpr (IS_BF16) {
        v0 = wb_bf16_u16_to_f32((uint16_t)(raw.x & 0xFFFFu));
        v1 = wb_bf16_u16_to_f32((uint16_t)(raw.x >> 16));
        v2 = wb_bf16_u16_to_f32((uint16_t)(raw.y & 0xFFFFu));
        v3 = wb_bf16_u16_to_f32((uint16_t)(raw.y >> 16));
    } else {
        const half* hp = reinterpret_cast<const half*>(&raw);
        v0 = __half2float(hp[0]); v1 = __half2float(hp[1]);
        v2 = __half2float(hp[2]); v3 = __half2float(hp[3]);
    }
    v0 *= wb_v7_rand_sign128(i0 + 0);
    v1 *= wb_v7_rand_sign128(i0 + 1);
    v2 *= wb_v7_rand_sign128(i0 + 2);
    v3 *= wb_v7_rand_sign128(i0 + 3);
    wb_fwht128_reg(v0, v1, v2, v3, lane);

    *reinterpret_cast<half2*>(y_out + base + 0) = __floats2half2_rn(v0 * INV_SQRT128, v1 * INV_SQRT128);
    *reinterpret_cast<half2*>(y_out + base + 2) = __floats2half2_rn(v2 * INV_SQRT128, v3 * INV_SQRT128);
}

extern "C" int launch_wb_randh128_u16_to_f16(
    const uint16_t* x_in, half* y_out, int rows, int K, int is_bf16, void* stream_ptr
) {
    if ((K & 127) != 0 || rows <= 0 || K <= 0) return -1;
    wb_stream_t st = reinterpret_cast<wb_stream_t>(stream_ptr);
    int ng = K >> 7;
    int blocks = (rows * ng + 7) / 8;
    if (is_bf16) wb_randh128_u16_to_f16_kernel<true, false><<<blocks, 256, 0, st>>>(x_in, nullptr, y_out, rows, ng);
    else         wb_randh128_u16_to_f16_kernel<false, false><<<blocks, 256, 0, st>>>(x_in, nullptr, y_out, rows, ng);
    return WB_GET_LAST_ERR();
}

// =============================================================================
// 2. Static-Grid CUDA/HIP-Graph-Safe Token Grouping by Local Expert ID
// =============================================================================
__global__ __launch_bounds__(64)
void wb_moe_group_tokens_kernel(
    const int64_t* __restrict__ local_ids,
    int32_t* __restrict__ exp_cnt,
    int32_t* __restrict__ exp_kidx,
    int K_tot, int E_local, int max_m
) {
    int e = blockIdx.x;
    if (e >= E_local) return;
    int tid = threadIdx.x;
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    int32_t* dst = exp_kidx + (size_t)e * max_m;
    for (int k = tid; k < K_tot; k += 64) {
        if ((int)local_ids[k] == e) {
            int pos = atomicAdd(&s_cnt, 1);
            if (pos < max_m) dst[pos] = k;
        }
    }
    __syncthreads();
    if (tid == 0) exp_cnt[e] = (s_cnt < max_m) ? s_cnt : max_m;
}

// =============================================================================
// 3. Zero-Spill Multi-Token Register Dot Primitives (Standard Open edge_u32)
// =============================================================================
template <int BITS>
__device__ __forceinline__ void wb_dot_group_1tok(
    const uint32_t* __restrict__ src,
    const uint32_t* __restrict__ edge_u32,
    const half2* __restrict__ x_g,
    float& acc
) {
    int s = 0;
    if constexpr (BITS == 4) {
        uint4 v0 = *reinterpret_cast<const uint4*>(src);
        uint4 v1 = *reinterpret_cast<const uint4*>(src + 4);
        #define WB_DO_W4_1(W, TBASE) \
            for (int k = 0; k < 8; ++k) { \
                uint32_t ev = WB_LDG(edge_u32 + ((s << 4) | (int)((W >> (k * 4)) & 15u))); \
                s = (int)(ev & 0x3FFu); \
                float q0 = (float)(((int32_t)ev << 8) >> 24); \
                float q1 = (float)((int32_t)ev >> 24); \
                float2 xv = __half22float2(x_g[(TBASE) + k]); \
                acc = fmaf(q0, xv.x, fmaf(q1, xv.y, acc)); \
            }
        WB_DO_W4_1(v0.x, 0);  WB_DO_W4_1(v0.y, 8);  WB_DO_W4_1(v0.z, 16); WB_DO_W4_1(v0.w, 24);
        WB_DO_W4_1(v1.x, 32); WB_DO_W4_1(v1.y, 40); WB_DO_W4_1(v1.z, 48); WB_DO_W4_1(v1.w, 56);
        #undef WB_DO_W4_1
    } else if constexpr (BITS == 2) {
        uint4 v = *reinterpret_cast<const uint4*>(src);
        #define WB_DO_W2_1(W, TBASE) \
            for (int k = 0; k < 16; ++k) { \
                uint32_t ev = WB_LDG(edge_u32 + ((s << 2) | (int)((W >> (k * 2)) & 3u))); \
                s = (int)(ev & 0x3FFu); \
                float q0 = (float)(((int32_t)ev << 8) >> 24); \
                float q1 = (float)((int32_t)ev >> 24); \
                float2 xv = __half22float2(x_g[(TBASE) + k]); \
                acc = fmaf(q0, xv.x, fmaf(q1, xv.y, acc)); \
            }
        WB_DO_W2_1(v.x, 0); WB_DO_W2_1(v.y, 16); WB_DO_W2_1(v.z, 32); WB_DO_W2_1(v.w, 48);
        #undef WB_DO_W2_1
    } else {
        uint2 a = *reinterpret_cast<const uint2*>(src);
        uint2 b = *reinterpret_cast<const uint2*>(src + 2);
        uint2 c = *reinterpret_cast<const uint2*>(src + 4);
        uint64_t buf = ((uint64_t)a.y << 32) | (uint64_t)a.x;
        #define WB_STEP3_1(TIDX) { \
            uint32_t ev = WB_LDG(edge_u32 + ((s << 3) | (int)(buf & 7u))); \
            s = (int)(ev & 0x3FFu); \
            float q0 = (float)(((int32_t)ev << 8) >> 24); \
            float q1 = (float)((int32_t)ev >> 24); \
            float2 xv = __half22float2(x_g[TIDX]); \
            acc = fmaf(q0, xv.x, fmaf(q1, xv.y, acc)); \
            buf >>= 3; \
        }
        for (int t = 0; t < 21; ++t) WB_STEP3_1(t);
        buf |= ((uint64_t)b.x << 1);
        for (int t = 21; t < 32; ++t) WB_STEP3_1(t);
        buf = ((uint64_t)c.x << 32) | (uint64_t)b.y;
        for (int t = 32; t < 53; ++t) WB_STEP3_1(t);
        buf |= ((uint64_t)c.y << 1);
        for (int t = 53; t < 64; ++t) WB_STEP3_1(t);
        #undef WB_STEP3_1
    }
}

template <int BITS, int T_TILE, bool FULL_TILE>
__device__ __forceinline__ void wb_dot_step_mt(
    int& s, int u, int idx,
    const uint32_t* __restrict__ edge_u32,
    const half2* const* __restrict__ s_xbase,
    int m_cnt,
    float (&acc)[T_TILE]
) {
    uint32_t ev = WB_LDG(edge_u32 + ((s << BITS) | u));
    s = (int)(ev & 0x3FFu);
    float q0 = (float)(((int32_t)ev << 8) >> 24);
    float q1 = (float)((int32_t)ev >> 24);
    #pragma unroll
    for (int j = 0; j < T_TILE; ++j) {
        if (FULL_TILE || j < m_cnt) {
            float2 xv = __half22float2(s_xbase[j][idx]);
            acc[j] = fmaf(q0, xv.x, fmaf(q1, xv.y, acc[j]));
        }
    }
}

template <int BITS, int T_TILE, bool FULL_TILE>
__device__ __forceinline__ void wb_dot_group_mt(
    const uint32_t* __restrict__ src,
    int g_off64,
    const uint32_t* __restrict__ edge_u32,
    const half2* const* __restrict__ s_xbase,
    int m_cnt,
    float (&acc)[T_TILE]
) {
    int s = 0;
    if constexpr (BITS == 4) {
        uint4 v0 = *reinterpret_cast<const uint4*>(src);
        uint4 v1 = *reinterpret_cast<const uint4*>(src + 4);
        #define WB_DO_W4_M(W, TBASE) \
            for (int k = 0; k < 8; ++k) { \
                wb_dot_step_mt<4, T_TILE, FULL_TILE>(s, (int)((W >> (k * 4)) & 15u), g_off64 + (TBASE) + k, edge_u32, s_xbase, m_cnt, acc); \
            }
        WB_DO_W4_M(v0.x, 0);  WB_DO_W4_M(v0.y, 8);  WB_DO_W4_M(v0.z, 16); WB_DO_W4_M(v0.w, 24);
        WB_DO_W4_M(v1.x, 32); WB_DO_W4_M(v1.y, 40); WB_DO_W4_M(v1.z, 48); WB_DO_W4_M(v1.w, 56);
        #undef WB_DO_W4_M
    } else if constexpr (BITS == 2) {
        uint4 v = *reinterpret_cast<const uint4*>(src);
        #define WB_DO_W2_M(W, TBASE) \
            for (int k = 0; k < 16; ++k) { \
                wb_dot_step_mt<2, T_TILE, FULL_TILE>(s, (int)((W >> (k * 2)) & 3u), g_off64 + (TBASE) + k, edge_u32, s_xbase, m_cnt, acc); \
            }
        WB_DO_W2_M(v.x, 0); WB_DO_W2_M(v.y, 16); WB_DO_W2_M(v.z, 32); WB_DO_W2_M(v.w, 48);
        #undef WB_DO_W2_M
    } else {
        uint2 a = *reinterpret_cast<const uint2*>(src);
        uint2 b = *reinterpret_cast<const uint2*>(src + 2);
        uint2 c = *reinterpret_cast<const uint2*>(src + 4);
        uint64_t buf = ((uint64_t)a.y << 32) | (uint64_t)a.x;
        for (int t = 0; t < 21; ++t) { wb_dot_step_mt<3, T_TILE, FULL_TILE>(s, (int)(buf & 7u), g_off64 + t, edge_u32, s_xbase, m_cnt, acc); buf >>= 3; }
        buf |= ((uint64_t)b.x << 1);
        for (int t = 21; t < 32; ++t) { wb_dot_step_mt<3, T_TILE, FULL_TILE>(s, (int)(buf & 7u), g_off64 + t, edge_u32, s_xbase, m_cnt, acc); buf >>= 3; }
        buf = ((uint64_t)c.x << 32) | (uint64_t)b.y;
        for (int t = 32; t < 53; ++t) { wb_dot_step_mt<3, T_TILE, FULL_TILE>(s, (int)(buf & 7u), g_off64 + t, edge_u32, s_xbase, m_cnt, acc); buf >>= 3; }
        buf |= ((uint64_t)c.y << 1);
        for (int t = 53; t < 64; ++t) { wb_dot_step_mt<3, T_TILE, FULL_TILE>(s, (int)(buf & 7u), g_off64 + t, edge_u32, s_xbase, m_cnt, acc); buf >>= 3; }
    }
}

// =============================================================================
// 4. Grouped & Direct SwiGLU Gate+Up and Down EP Kernels (Zero Wave-Tail Waste!)
// =============================================================================
template <int BITS, int LANES_PER_ROW, int T_TILE>
__global__ __launch_bounds__(128)
void wb_f2_moe_grouped_gate_up_kernel(
    const uint32_t* __restrict__ gu_p,
    const half* __restrict__ gu_sc_row,
    const half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_kidx,
    const uint32_t* __restrict__ edge_u32,
    half* __restrict__ mid_out,
    int I, int n_groups, int K_top, int max_m, float swiglu_limit
) {
    int e_id = blockIdx.y;
    int tile_id = blockIdx.z;
    int cnt = exp_cnt[e_id];
    int m0 = tile_id * T_TILE;
    if (m0 >= cnt) return;

    int tid = threadIdx.x;
    int m_cnt = (cnt - m0 < T_TILE) ? (cnt - m0) : T_TILE;
    __shared__ int32_t s_kidx[T_TILE];
    __shared__ const half2* s_xbase[T_TILE];

    int H2 = n_groups * 64;
    if (tid < m_cnt) {
        int ki = exp_kidx[(size_t)e_id * max_m + m0 + tid];
        s_kidx[tid] = ki;
        s_xbase[tid] = reinterpret_cast<const half2*>(x_rot_f16) + (size_t)(ki / K_top) * H2;
    }
    __syncthreads();

    constexpr int WPG = (BITS == 2) ? 4 : ((BITS == 3) ? 6 : 8);
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    constexpr float IH_SCALE = 0.1084652289f;

    int sub_lane = tid & (LANES_PER_ROW - 1);
    int rg_id = tid / LANES_PER_ROW;
    int r = blockIdx.x * ROWS_PER_BLK + rg_id;
    if (r >= I) return;

    int M2 = 2 * I;
    size_t gate_row = (size_t)e_id * M2 + (size_t)r;
    size_t up_row   = (size_t)e_id * M2 + (size_t)(r + I);
    size_t gate_base = gate_row * n_groups;
    size_t up_base   = up_row * n_groups;
    float sc_g = __half2float(gu_sc_row[gate_row]) * IH_SCALE;
    float sc_u = __half2float(gu_sc_row[up_row])   * IH_SCALE;

    if (m_cnt == 1) {
        const half2* x0 = s_xbase[0];
        float ag = 0.0f, au = 0.0f;
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            const half2* xg = x0 + g * 64;
            wb_dot_group_1tok<BITS>(gu_p + (gate_base + (size_t)g) * WPG, edge_u32, xg, ag);
            wb_dot_group_1tok<BITS>(gu_p + (up_base   + (size_t)g) * WPG, edge_u32, xg, au);
        }
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
            ag += WB_SHFL_DOWN_W(ag, off, LANES_PER_ROW);
            au += WB_SHFL_DOWN_W(au, off, LANES_PER_ROW);
        }
        if (sub_lane == 0) {
            float gv = ag * sc_g, uv = au * sc_u;
            if (swiglu_limit > 0.0f) {
                if (gv > swiglu_limit) gv = swiglu_limit;
                if (uv > swiglu_limit) uv = swiglu_limit;
                else if (uv < -swiglu_limit) uv = -swiglu_limit;
            }
            mid_out[(size_t)s_kidx[0] * I + r] = __float2half((gv / (1.0f + expf(-gv))) * uv);
        }
        return;
    }

    float acc_g[T_TILE], acc_u[T_TILE];
    #pragma unroll
    for (int j = 0; j < T_TILE; ++j) { acc_g[j] = 0.0f; acc_u[j] = 0.0f; }

    if (m_cnt == T_TILE) {
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            wb_dot_group_mt<BITS, T_TILE, true>(gu_p + (gate_base + (size_t)g) * WPG, g * 64, edge_u32, s_xbase, T_TILE, acc_g);
            wb_dot_group_mt<BITS, T_TILE, true>(gu_p + (up_base   + (size_t)g) * WPG, g * 64, edge_u32, s_xbase, T_TILE, acc_u);
        }
    } else {
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            wb_dot_group_mt<BITS, T_TILE, false>(gu_p + (gate_base + (size_t)g) * WPG, g * 64, edge_u32, s_xbase, m_cnt, acc_g);
            wb_dot_group_mt<BITS, T_TILE, false>(gu_p + (up_base   + (size_t)g) * WPG, g * 64, edge_u32, s_xbase, m_cnt, acc_u);
        }
    }
    #pragma unroll
    for (int j = 0; j < T_TILE; ++j) {
        if (j < m_cnt) {
            #pragma unroll
            for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
                acc_g[j] += WB_SHFL_DOWN_W(acc_g[j], off, LANES_PER_ROW);
                acc_u[j] += WB_SHFL_DOWN_W(acc_u[j], off, LANES_PER_ROW);
            }
            if (sub_lane == 0) {
                float gv = acc_g[j] * sc_g, uv = acc_u[j] * sc_u;
                if (swiglu_limit > 0.0f) {
                    if (gv > swiglu_limit) gv = swiglu_limit;
                    if (uv > swiglu_limit) uv = swiglu_limit;
                    else if (uv < -swiglu_limit) uv = -swiglu_limit;
                }
                mid_out[(size_t)s_kidx[j] * I + r] = __float2half((gv / (1.0f + expf(-gv))) * uv);
            }
        }
    }
}

template <int BITS, int LANES_PER_ROW, int T_TILE>
__global__ __launch_bounds__(128)
void wb_f2_moe_grouped_down_kernel(
    const uint32_t* __restrict__ dn_p,
    const half* __restrict__ dn_sc_row,
    const half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ exp_cnt,
    const int32_t* __restrict__ exp_kidx,
    const float* __restrict__ topk_w,
    const uint32_t* __restrict__ edge_u32,
    half* __restrict__ dn_out,
    int H, int n_groups, int max_m
) {
    int e_id = blockIdx.y;
    int tile_id = blockIdx.z;
    int cnt = exp_cnt[e_id];
    int m0 = tile_id * T_TILE;
    if (m0 >= cnt) return;

    int tid = threadIdx.x;
    int m_cnt = (cnt - m0 < T_TILE) ? (cnt - m0) : T_TILE;
    __shared__ int32_t s_kidx[T_TILE];
    __shared__ const half2* s_mbase[T_TILE];

    int I2 = n_groups * 64;
    if (tid < m_cnt) {
        int ki = exp_kidx[(size_t)e_id * max_m + m0 + tid];
        s_kidx[tid] = ki;
        s_mbase[tid] = reinterpret_cast<const half2*>(mid_rot_f16) + (size_t)ki * I2;
    }
    __syncthreads();

    constexpr int WPG = (BITS == 2) ? 4 : ((BITS == 3) ? 6 : 8);
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    constexpr float IH_SCALE = 0.1084652289f;

    int sub_lane = tid & (LANES_PER_ROW - 1);
    int rg_id = tid / LANES_PER_ROW;
    int r = blockIdx.x * ROWS_PER_BLK + rg_id;
    if (r >= H) return;

    size_t row_idx = (size_t)e_id * H + (size_t)r;
    size_t row_base = row_idx * n_groups;
    float base_sc = __half2float(dn_sc_row[row_idx]) * IH_SCALE;

    if (m_cnt == 1) {
        const half2* m0p = s_mbase[0];
        float a = 0.0f;
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            wb_dot_group_1tok<BITS>(dn_p + (row_base + (size_t)g) * WPG, edge_u32, m0p + g * 64, a);
        }
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) a += WB_SHFL_DOWN_W(a, off, LANES_PER_ROW);
        if (sub_lane == 0) {
            int ki = s_kidx[0];
            dn_out[(size_t)ki * H + r] = __float2half(a * (base_sc * topk_w[ki]));
        }
        return;
    }

    float acc[T_TILE];
    #pragma unroll
    for (int j = 0; j < T_TILE; ++j) acc[j] = 0.0f;

    if (m_cnt == T_TILE) {
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            wb_dot_group_mt<BITS, T_TILE, true>(dn_p + (row_base + (size_t)g) * WPG, g * 64, edge_u32, s_mbase, T_TILE, acc);
        }
    } else {
        for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
            wb_dot_group_mt<BITS, T_TILE, false>(dn_p + (row_base + (size_t)g) * WPG, g * 64, edge_u32, s_mbase, m_cnt, acc);
        }
    }
    #pragma unroll
    for (int j = 0; j < T_TILE; ++j) {
        if (j < m_cnt) {
            #pragma unroll
            for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) acc[j] += WB_SHFL_DOWN_W(acc[j], off, LANES_PER_ROW);
            if (sub_lane == 0) {
                int ki = s_kidx[j];
                dn_out[(size_t)ki * H + r] = __float2half(acc[j] * (base_sc * topk_w[ki]));
            }
        }
    }
}

template <int BITS, int LANES_PER_ROW>
__global__ __launch_bounds__(128)
void wb_f2_moe_direct_gate_up_kernel(
    const uint32_t* __restrict__ gu_p,
    const half* __restrict__ gu_sc_row,
    const half* __restrict__ x_rot_f16,
    const int64_t* __restrict__ local_ids,
    const uint32_t* __restrict__ edge_u32,
    half* __restrict__ mid_out,
    int I, int n_groups, int K_top, float swiglu_limit
) {
    int k_idx = blockIdx.y;
    int e_id = (int)local_ids[k_idx];
    if (e_id < 0) return;

    constexpr int WPG = (BITS == 2) ? 4 : ((BITS == 3) ? 6 : 8);
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    constexpr float IH_SCALE = 0.1084652289f;

    int tid = threadIdx.x;
    int sub_lane = tid & (LANES_PER_ROW - 1);
    int r = blockIdx.x * ROWS_PER_BLK + (tid / LANES_PER_ROW);
    if (r >= I) return;

    const half2* x_tok = reinterpret_cast<const half2*>(x_rot_f16) + (size_t)(k_idx / K_top) * (n_groups * 64);
    int M2 = 2 * I;
    size_t gate_row = (size_t)e_id * M2 + (size_t)r;
    size_t up_row   = (size_t)e_id * M2 + (size_t)(r + I);
    float ag = 0.0f, au = 0.0f;
    for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
        const half2* xg = x_tok + g * 64;
        wb_dot_group_1tok<BITS>(gu_p + (gate_row * n_groups + (size_t)g) * WPG, edge_u32, xg, ag);
        wb_dot_group_1tok<BITS>(gu_p + (up_row   * n_groups + (size_t)g) * WPG, edge_u32, xg, au);
    }
    #pragma unroll
    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
        ag += WB_SHFL_DOWN_W(ag, off, LANES_PER_ROW);
        au += WB_SHFL_DOWN_W(au, off, LANES_PER_ROW);
    }
    if (sub_lane == 0) {
        float gv = ag * (__half2float(gu_sc_row[gate_row]) * IH_SCALE);
        float uv = au * (__half2float(gu_sc_row[up_row])   * IH_SCALE);
        if (swiglu_limit > 0.0f) {
            if (gv > swiglu_limit) gv = swiglu_limit;
            if (uv > swiglu_limit) uv = swiglu_limit;
            else if (uv < -swiglu_limit) uv = -swiglu_limit;
        }
        mid_out[(size_t)k_idx * I + r] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

template <int BITS, int LANES_PER_ROW>
__global__ __launch_bounds__(128)
void wb_f2_moe_direct_down_kernel(
    const uint32_t* __restrict__ dn_p,
    const half* __restrict__ dn_sc_row,
    const half* __restrict__ mid_rot_f16,
    const int64_t* __restrict__ local_ids,
    const float* __restrict__ topk_w,
    const uint32_t* __restrict__ edge_u32,
    half* __restrict__ dn_out,
    int H, int n_groups
) {
    int k_idx = blockIdx.y;
    int e_id = (int)local_ids[k_idx];
    if (e_id < 0) return;

    constexpr int WPG = (BITS == 2) ? 4 : ((BITS == 3) ? 6 : 8);
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    constexpr float IH_SCALE = 0.1084652289f;

    int tid = threadIdx.x;
    int sub_lane = tid & (LANES_PER_ROW - 1);
    int r = blockIdx.x * ROWS_PER_BLK + (tid / LANES_PER_ROW);
    if (r >= H) return;

    const half2* m_tok = reinterpret_cast<const half2*>(mid_rot_f16) + (size_t)k_idx * (n_groups * 64);
    size_t row_idx = (size_t)e_id * H + (size_t)r;
    float a = 0.0f;
    for (int g = sub_lane; g < n_groups; g += LANES_PER_ROW) {
        wb_dot_group_1tok<BITS>(dn_p + (row_idx * n_groups + (size_t)g) * WPG, edge_u32, m_tok + g * 64, a);
    }
    #pragma unroll
    for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) a += WB_SHFL_DOWN_W(a, off, LANES_PER_ROW);
    if (sub_lane == 0) {
        float sc = __half2float(dn_sc_row[row_idx]) * IH_SCALE * topk_w[k_idx];
        dn_out[(size_t)k_idx * H + r] = __float2half(a * sc);
    }
}

template <bool OUT_IS_BF16>
__global__ void wb_moe_reduce_kernel(
    const half* __restrict__ dn_out,
    const int64_t* __restrict__ local_ids,
    uint16_t* __restrict__ out_u16,
    int H, int K_top
) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (h >= H) return;
    float sum = 0.0f;
    int base = t * K_top;
    for (int k = 0; k < K_top; ++k) {
        if (local_ids[base + k] >= 0) sum += __half2float(dn_out[(size_t)(base + k) * H + h]);
    }
    if constexpr (OUT_IS_BF16) {
        out_u16[(size_t)t * H + h] = wb_f32_to_bf16_u16(sum);
    } else {
        half hv = __float2half(sum);
        out_u16[(size_t)t * H + h] = *reinterpret_cast<uint16_t*>(&hv);
    }
}

template <int BITS>
static void dispatch_wb_moe_ep(
    const uint32_t* gu_p, const half* gu_sc_row,
    const uint32_t* dn_p, const half* dn_sc_row,
    const int64_t* local_ids, const float* topk_w,
    const uint32_t* edge_u32,
    half* x_rot_f16, half* mid_f16, half* mid_rot_f16, half* dn_f16,
    int32_t* exp_cnt, int32_t* exp_kidx,
    int T, int H, int I, int K_top, int E_local, int max_m,
    float swiglu_limit, int use_grouped, wb_stream_t st
) {
    int K_tot = T * K_top;
    int ng_h = H >> 7;
    int ng_i = I >> 7;
    int b_rot_m = (K_tot * ng_i + 7) / 8;
    bool dn_div8 = ((ng_i & 7) == 0);

    if (use_grouped && T >= 8) {
        wb_moe_group_tokens_kernel<<<E_local, 64, 0, st>>>(local_ids, exp_cnt, exp_kidx, K_tot, E_local, max_m);
        if (T >= 48) {
            constexpr int TT = 8;
            int mt = (max_m + TT - 1) / TT;
            wb_f2_moe_grouped_gate_up_kernel<BITS, 8, TT><<<dim3((I + 15) / 16, E_local, mt), 128, 0, st>>>(
                gu_p, gu_sc_row, x_rot_f16, exp_cnt, exp_kidx, edge_u32, mid_f16, I, ng_h, K_top, max_m, swiglu_limit);
            wb_randh128_u16_to_f16_kernel<false, true><<<b_rot_m, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(mid_f16), local_ids, mid_rot_f16, K_tot, ng_i);
            if (dn_div8)
                wb_f2_moe_grouped_down_kernel<BITS, 8, TT><<<dim3((H + 15) / 16, E_local, mt), 128, 0, st>>>(
                    dn_p, dn_sc_row, mid_rot_f16, exp_cnt, exp_kidx, topk_w, edge_u32, dn_f16, H, ng_i, max_m);
            else
                wb_f2_moe_grouped_down_kernel<BITS, 2, TT><<<dim3((H + 63) / 64, E_local, mt), 128, 0, st>>>(
                    dn_p, dn_sc_row, mid_rot_f16, exp_cnt, exp_kidx, topk_w, edge_u32, dn_f16, H, ng_i, max_m);
        } else {
            constexpr int TT = 4;
            int mt = (max_m + TT - 1) / TT;
            wb_f2_moe_grouped_gate_up_kernel<BITS, 8, TT><<<dim3((I + 15) / 16, E_local, mt), 128, 0, st>>>(
                gu_p, gu_sc_row, x_rot_f16, exp_cnt, exp_kidx, edge_u32, mid_f16, I, ng_h, K_top, max_m, swiglu_limit);
            wb_randh128_u16_to_f16_kernel<false, true><<<b_rot_m, 256, 0, st>>>(
                reinterpret_cast<const uint16_t*>(mid_f16), local_ids, mid_rot_f16, K_tot, ng_i);
            if (dn_div8)
                wb_f2_moe_grouped_down_kernel<BITS, 8, TT><<<dim3((H + 15) / 16, E_local, mt), 128, 0, st>>>(
                    dn_p, dn_sc_row, mid_rot_f16, exp_cnt, exp_kidx, topk_w, edge_u32, dn_f16, H, ng_i, max_m);
            else
                wb_f2_moe_grouped_down_kernel<BITS, 2, TT><<<dim3((H + 63) / 64, E_local, mt), 128, 0, st>>>(
                    dn_p, dn_sc_row, mid_rot_f16, exp_cnt, exp_kidx, topk_w, edge_u32, dn_f16, H, ng_i, max_m);
        }
    } else {
        wb_f2_moe_direct_gate_up_kernel<BITS, 8><<<dim3((I + 15) / 16, K_tot), 128, 0, st>>>(
            gu_p, gu_sc_row, x_rot_f16, local_ids, edge_u32, mid_f16, I, ng_h, K_top, swiglu_limit);
        wb_randh128_u16_to_f16_kernel<false, true><<<b_rot_m, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(mid_f16), local_ids, mid_rot_f16, K_tot, ng_i);
        if (dn_div8)
            wb_f2_moe_direct_down_kernel<BITS, 8><<<dim3((H + 15) / 16, K_tot), 128, 0, st>>>(
                dn_p, dn_sc_row, mid_rot_f16, local_ids, topk_w, edge_u32, dn_f16, H, ng_i);
        else
            wb_f2_moe_direct_down_kernel<BITS, 2><<<dim3((H + 63) / 64, K_tot), 128, 0, st>>>(
                dn_p, dn_sc_row, mid_rot_f16, local_ids, topk_w, edge_u32, dn_f16, H, ng_i);
    }
}

extern "C" int launch_wb_f2_moe_universal_ep(
    const uint32_t* gu_p, const half* gu_sc_row,
    const uint32_t* dn_p, const half* dn_sc_row,
    const uint16_t* x_u16, const int64_t* local_ids, const float* topk_w,
    const uint32_t* edge_u32,
    half* x_rot_f16, half* mid_f16, half* mid_rot_f16, half* dn_f16, uint16_t* out_u16,
    int32_t* exp_cnt, int32_t* exp_kidx,
    int T, int H, int I, int K_top, int E_local, int max_m,
    int bits, int x_is_bf16, float swiglu_limit, int use_grouped, void* stream_ptr
) {
    if ((H & 127) != 0 || (I & 127) != 0 || T <= 0 || K_top <= 0 || E_local <= 0 || (bits != 2 && bits != 3 && bits != 4)) return -1;
    wb_stream_t st = reinterpret_cast<wb_stream_t>(stream_ptr);
    int ng_h = H >> 7;
    int b_rot_x = (T * ng_h + 7) / 8;
    if (x_is_bf16) wb_randh128_u16_to_f16_kernel<true, false><<<b_rot_x, 256, 0, st>>>(x_u16, nullptr, x_rot_f16, T, ng_h);
    else           wb_randh128_u16_to_f16_kernel<false, false><<<b_rot_x, 256, 0, st>>>(x_u16, nullptr, x_rot_f16, T, ng_h);

    if (bits == 4)      dispatch_wb_moe_ep<4>(gu_p, gu_sc_row, dn_p, dn_sc_row, local_ids, topk_w, edge_u32, x_rot_f16, mid_f16, mid_rot_f16, dn_f16, exp_cnt, exp_kidx, T, H, I, K_top, E_local, max_m, swiglu_limit, use_grouped, st);
    else if (bits == 3) dispatch_wb_moe_ep<3>(gu_p, gu_sc_row, dn_p, dn_sc_row, local_ids, topk_w, edge_u32, x_rot_f16, mid_f16, mid_rot_f16, dn_f16, exp_cnt, exp_kidx, T, H, I, K_top, E_local, max_m, swiglu_limit, use_grouped, st);
    else                dispatch_wb_moe_ep<2>(gu_p, gu_sc_row, dn_p, dn_sc_row, local_ids, topk_w, edge_u32, x_rot_f16, mid_f16, mid_rot_f16, dn_f16, exp_cnt, exp_kidx, T, H, I, K_top, E_local, max_m, swiglu_limit, use_grouped, st);

    dim3 g_red((H + 255) / 256, T);
    if (x_is_bf16) wb_moe_reduce_kernel<true><<<g_red, 256, 0, st>>>(dn_f16, local_ids, out_u16, H, K_top);
    else           wb_moe_reduce_kernel<false><<<g_red, 256, 0, st>>>(dn_f16, local_ids, out_u16, H, K_top);
    return WB_GET_LAST_ERR();
}

// =============================================================================
// 5. Fused mHC Post-Mix Kernel (Replaces 6 PyTorch Ops per Sublayer -> 1 Kernel)
// =============================================================================
__global__ __launch_bounds__(256)
void wb_mhc_post_bf16_kernel(
    const uint16_t* __restrict__ sub_bf16,
    const uint16_t* __restrict__ res_bf16,
    const float* __restrict__ post_f32,
    const float* __restrict__ comb_f32,
    uint16_t* __restrict__ out_bf16,
    int D
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D) return;
    float sv = wb_bf16_u16_to_f32(sub_bf16[(size_t)b * D + d]);
    const uint16_t* rb = res_bf16 + (size_t)b * 4 * D;
    float r0 = wb_bf16_u16_to_f32(rb[0 * D + d]);
    float r1 = wb_bf16_u16_to_f32(rb[1 * D + d]);
    float r2 = wb_bf16_u16_to_f32(rb[2 * D + d]);
    float r3 = wb_bf16_u16_to_f32(rb[3 * D + d]);
    const float* p = post_f32 + b * 4;
    const float* c = comb_f32 + b * 16;
    uint16_t* ob = out_bf16 + (size_t)b * 4 * D;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y = p[j] * sv + c[0 * 4 + j] * r0 + c[1 * 4 + j] * r1 + c[2 * 4 + j] * r2 + c[3 * 4 + j] * r3;
        ob[j * D + d] = wb_f32_to_bf16_u16(y);
    }
}

extern "C" int launch_wb_mhc_post_bf16(
    const uint16_t* sub_bf16, const uint16_t* res_bf16,
    const float* post_f32, const float* comb_f32, uint16_t* out_bf16,
    int B, int D, void* stream_ptr
) {
    if (B <= 0 || D <= 0) return -1;
    wb_stream_t st = reinterpret_cast<wb_stream_t>(stream_ptr);
    wb_mhc_post_bf16_kernel<<<dim3((D + 255) / 256, B), 256, 0, st>>>(sub_bf16, res_bf16, post_f32, comb_f32, out_bf16, D);
    return WB_GET_LAST_ERR();
}
