// =============================================================================
// WarpBit v0.9 — Universal CUDA + AMD ROCm/HIP + Hygon DCU Fused Hybrid Kernels
//   (Mamba-2 SSM Step + Static-KV NoPE GQA + Marlin H4 Top-K MoE + Top-K Router)
//
// Portability:
//   - NVIDIA CUDA: Turing sm_75 (T4/RTX 20xx) -> Ampere sm_80/86 -> Ada sm_89 (L4/40xx)
//                  -> Hopper sm_90 (H100) -> Blackwell sm_120 (RTX 50xx)
//   - AMD ROCm/HIP: RDNA 3/4 (gfx1100/1101/1200/1201, 32-lane)
//                   & CDNA (gfx90a/942, 64-lane) via `bash csrc/build_hip.sh`
//   - Hygon DCU (gfx926/928) via `bash csrc/build_hip.sh`
//
// Zero `mamba-ssm` / `causal-conv1d` dependency. 100% CUDA/HIP-Graph capturable.
// Dynamic SM/CU persistent grid auto-scaling via WB_GET_MP_COUNT.
// =============================================================================

#include "warpbit_compat.h"

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

static int g_nemo_mps = 0;

static inline void ensure_nemo_init() {
    if (g_nemo_mps <= 0) {
        int dev = 0, mps = 58;
        WB_GET_DEVICE(&dev);
        WB_GET_MP_COUNT(&mps, dev);
        g_nemo_mps = mps > 0 ? mps : 58;
    }
}

__device__ __forceinline__ float bf16_to_f32(u16 bits) { return wb_bf16_u16_to_f32(bits); }
__device__ __forceinline__ u16   f32_to_bf16(float v)  { return wb_f32_to_bf16_u16(v); }
__device__ __forceinline__ float fp16_to_f32(u16 bits) { return wb_f16_to_f32(bits); }
__device__ __forceinline__ u16   f32_to_fp16(float v)  { return wb_f32_to_f16(v); }

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// =============================================================================
// 1. FUSED MAMBA-2 B=1 STEP (~19-25 us/layer, 0.44-0.58 ms for 23 layers!)
// =============================================================================

__global__ void mamba2_conv1d_step_kernel(
    const u16* __restrict__ proj_bf16,      // [inter + conv_dim + num_heads]
    u16* __restrict__ conv_state_bf16,      // [conv_dim, 4] in-place roll & update
    const u16* __restrict__ conv_w_bf16,    // [conv_dim, 4]
    const u16* __restrict__ conv_b_bf16,    // [conv_dim] (nullable)
    float* __restrict__ conv_out_f32,       // [conv_dim]
    int inter, int conv_dim
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    u16* st = conv_state_bf16 + (size_t)c * 4;
    const u16 s0 = st[1];
    const u16 s1 = st[2];
    const u16 s2 = st[3];
    const u16 s3 = proj_bf16[inter + c];
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;

    const u16* w = conv_w_bf16 + (size_t)c * 4;
    float acc = bf16_to_f32(s0) * bf16_to_f32(w[0])
              + bf16_to_f32(s1) * bf16_to_f32(w[1])
              + bf16_to_f32(s2) * bf16_to_f32(w[2])
              + bf16_to_f32(s3) * bf16_to_f32(w[3]);
    if (conv_b_bf16 != nullptr) acc += bf16_to_f32(conv_b_bf16[c]);
    conv_out_f32[c] = silu_f32(acc);
}

__global__ void mamba2_ssm_step_kernel(
    const u16* __restrict__ proj_bf16,
    const float* __restrict__ conv_out_f32,
    float* __restrict__ ssm_state_f32,      // [num_heads, head_dim, state_size] FP32
    const float* __restrict__ A_log_f32,
    const float* __restrict__ D_f32,
    const float* __restrict__ dt_bias_f32,
    float* __restrict__ y_gated_f32,
    int num_heads, int head_dim, int n_groups, int state_size,
    int conv_dim, float dt_min, float dt_max
) {
    const int h = blockIdx.x;
    const int p = threadIdx.x;
    if (h >= num_heads || p >= head_dim) return;

    const int inter = num_heads * head_dim;
    const int heads_per_group = num_heads / n_groups;
    const int g = h / heads_per_group;

    extern __shared__ float smem[];
    float* sB = smem;
    float* sC = smem + state_size;
    const float* B_ptr = conv_out_f32 + inter + g * state_size;
    const float* C_ptr = conv_out_f32 + inter + n_groups * state_size + g * state_size;
    for (int n = p; n < state_size; n += blockDim.x) {
        sB[n] = B_ptr[n];
        sC[n] = C_ptr[n];
    }
    __syncthreads();

    const float dt_raw = bf16_to_f32(proj_bf16[inter + conv_dim + h]) + dt_bias_f32[h];
    float dt = (dt_raw > 20.0f) ? dt_raw : log1pf(expf(dt_raw));
    dt = fminf(fmaxf(dt, dt_min), dt_max);
    const float A_h = -expf(A_log_f32[h]);
    const float dA = expf(dt * A_h);

    const int idx = h * head_dim + p;
    const float x_hp = conv_out_f32[idx];
    const float dt_x = dt * x_hp;

    float4* st4 = reinterpret_cast<float4*>(ssm_state_f32 + ((size_t)h * head_dim + p) * state_size);
    const float4* b4 = reinterpret_cast<const float4*>(sB);
    const float4* c4 = reinterpret_cast<const float4*>(sC);
    const int n4 = state_size >> 2;

    float acc = 0.0f;
#pragma unroll 4
    for (int i = 0; i < n4; ++i) {
        float4 s = st4[i];
        const float4 b = b4[i];
        const float4 c = c4[i];
        s.x = s.x * dA + dt_x * b.x;
        s.y = s.y * dA + dt_x * b.y;
        s.z = s.z * dA + dt_x * b.z;
        s.w = s.w * dA + dt_x * b.w;
        st4[i] = s;
        acc += s.x * c.x + s.y * c.y + s.z * c.z + s.w * c.w;
    }

    const float y_hp = acc + x_hp * D_f32[h];
    const float gate_hp = bf16_to_f32(proj_bf16[idx]);
    y_gated_f32[idx] = y_hp * silu_f32(gate_hp);
}

__global__ void mamba2_grouped_rmsnorm_kernel(
    const float* __restrict__ y_gated_f32,
    const u16* __restrict__ norm_w_bf16,
    u16* __restrict__ out_bf16,
    int group_size, float eps
) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = g * group_size;

    float ss = 0.0f;
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = y_gated_f32[base + i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += WB_SHFL_XOR_32(ss, off);
    __shared__ float warp_ss[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += warp_ss[w];
        warp_ss[0] = rsqrtf(tot / (float)group_size + eps);
    }
    __syncthreads();
    const float rstd = warp_ss[0];
    for (int i = tid; i < group_size; i += blockDim.x) {
        float v = y_gated_f32[base + i] * rstd * bf16_to_f32(norm_w_bf16[base + i]);
        out_bf16[base + i] = f32_to_bf16(v);
    }
}

// =============================================================================
// 2. FUSED STATIC-KV NOPE GQA ATTENTION B=1 DECODE (CUDA + HIP portable!)
// =============================================================================

__global__ void gqa_nope_kv_write_kernel(
    const u16* __restrict__ k_in,
    const u16* __restrict__ v_in,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    const i64* __restrict__ cur_pos,
    int n_kv, int max_seq, int hd
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_kv * hd;
    if (idx >= total) return;
    const int kv_h = idx / hd;
    const int d = idx % hd;
    const i64 pos = cur_pos[0];
    const size_t dst = ((size_t)kv_h * max_seq + (size_t)pos) * hd + d;
    k_cache[dst] = k_in[idx];
    v_cache[dst] = v_in[idx];
}

__global__ void gqa_nope_decode_b1_kernel(
    const u16* __restrict__ q_in,
    const u16* __restrict__ k_cache,
    const u16* __restrict__ v_cache,
    const i64* __restrict__ cur_pos,
    u16* __restrict__ out_bf16,
    int n_q, int n_kv, int max_seq, int hd, float scale
) {
    const int hq = blockIdx.x;
    const int d = threadIdx.x;
    if (hq >= n_q || d >= hd) return;

    const int hkv = hq / (n_q / n_kv);
    const int seq_len = (int)cur_pos[0] + 1;
    const float q_d = bf16_to_f32(q_in[hq * hd + d]) * scale;

    const u16* k_base = k_cache + (size_t)hkv * max_seq * hd;
    const u16* v_base = v_cache + (size_t)hkv * max_seq * hd;

    const int lane = d & 31, warp = d >> 5;
    __shared__ float s_warp[8];
    __shared__ float s_dot;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_d = 0.0f;
    const int nw = (hd + 31) >> 5;

    for (int t = 0; t < seq_len; ++t) {
        const size_t off = (size_t)t * hd + d;
        float prod = q_d * bf16_to_f32(k_base[off]);
        for (int mask = 16; mask > 0; mask >>= 1) prod += WB_SHFL_XOR_32(prod, mask);
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int w = 0; w < nw; ++w) tot += s_warp[w];
            s_dot = tot;
        }
        __syncthreads();
        const float score = s_dot;

        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;
        o_d = o_d * alpha + p * bf16_to_f32(v_base[off]);
        m_max = new_m;
    }

    out_bf16[hq * hd + d] = f32_to_bf16(o_d / fmaxf(l_sum, 1e-12f));
}

// =============================================================================
// 3. FUSED H4 TOP-K MoE B=1 KERNEL (Branchless Marlin lop3 + f16x2 FMA, CUDA+HIP!)
// =============================================================================

__device__ __forceinline__ u32 marlin_deq_pair(u32 w, int shift) {
    u32 qs = w >> shift;
    u32 h = wb_lop3_ea(qs, 0x000F000Fu, 0x64006400u);
    return wb_f16x2_add(h, 0xE408E408u); // subtract fp16(1032.0) = 1024 + 8
}

__device__ __forceinline__ float h4_dot4_i8(u32 packed_u4, const uint4 xv) {
    u32 acc2 = 0u;
    acc2 = wb_f16x2_fma(marlin_deq_pair(packed_u4, 0),  xv.x, acc2);
    acc2 = wb_f16x2_fma(marlin_deq_pair(packed_u4, 4),  xv.y, acc2);
    acc2 = wb_f16x2_fma(marlin_deq_pair(packed_u4, 8),  xv.z, acc2);
    acc2 = wb_f16x2_fma(marlin_deq_pair(packed_u4, 12), xv.w, acc2);
    return fp16_to_f32((u16)(acc2 & 0xffffu)) + fp16_to_f32((u16)(acc2 >> 16));
}

__global__ void h4_moe_b1_fp16_kernel(
    const uint4* __restrict__ qt_all,     // [E, total_rt, groups, 2, 32] uint4
    const u16* __restrict__ sc_all,       // [E, rows, groups] fp16
    const u32* __restrict__ x_fp16x2,     // [k/2] if x_batched==0 else [top_k, k/2]
    const i64* __restrict__ top_k_idx,    // [top_k] on GPU
    u16* __restrict__ y_fp16,             // [top_k, rows] fp16
    int rows, int k, int top_k, int x_batched
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int groups = k >> 7;
    const int total_rt = rows >> 4;
    const int total_tasks = top_k * total_rt;

    const size_t e_qt_stride = (size_t)total_rt * (size_t)groups * 64ULL;
    const size_t e_sc_stride = (size_t)rows * (size_t)groups;
    const size_t x_stride = x_batched ? (size_t)(k >> 1) : 0ULL;

    constexpr int WARPS = 8;
    for (int task = blockIdx.x * WARPS + warp; task < total_tasks; task += gridDim.x * WARPS) {
        const int slot = task / total_rt;
        const int rt = task % total_rt;
        const int e_idx = (int)top_k_idx[slot];

        const uint4* qt_e = qt_all + (size_t)e_idx * e_qt_stride + ((size_t)rt * groups) * 64ULL;
        const u16* sc_e = sc_all + (size_t)e_idx * e_sc_stride;
        const u32* x_e = x_fp16x2 + (size_t)slot * x_stride;

        const int r0 = rt * 16 + g;
        const int r1 = r0 + 8;
        const u16* s0_p = sc_e + (size_t)r0 * groups;
        const u16* s1_p = sc_e + (size_t)r1 * groups;

        float tot0 = 0.0f, tot1 = 0.0f;
        for (int grp = 0; grp < groups; ++grp) {
            const uint4* gp = qt_e + (size_t)grp * 64ULL;
            const uint4 p0 = gp[lane];
            const uint4 p1 = gp[32 + lane];
            const uint4* xg4 = reinterpret_cast<const uint4*>(x_e + (size_t)grp * 64ULL + t * 16);
            const uint4 x0 = xg4[0], x1 = xg4[1], x2 = xg4[2], x3 = xg4[3];

            float d0 = h4_dot4_i8(p0.x, x0) + h4_dot4_i8(p0.y, x1)
                     + h4_dot4_i8(p0.z, x2) + h4_dot4_i8(p0.w, x3);
            float d1 = h4_dot4_i8(p1.x, x0) + h4_dot4_i8(p1.y, x1)
                     + h4_dot4_i8(p1.z, x2) + h4_dot4_i8(p1.w, x3);

            tot0 = fmaf(d0, fp16_to_f32(s0_p[grp]), tot0);
            tot1 = fmaf(d1, fp16_to_f32(s1_p[grp]), tot1);
        }
        tot0 += WB_SHFL_XOR_32(tot0, 1);
        tot0 += WB_SHFL_XOR_32(tot0, 2);
        tot1 += WB_SHFL_XOR_32(tot1, 1);
        tot1 += WB_SHFL_XOR_32(tot1, 2);
        if (t == 0) {
            u16* y_e = y_fp16 + (size_t)slot * rows;
            y_e[r0] = f32_to_fp16(tot0);
            y_e[r1] = f32_to_fp16(tot1);
        }
    }
}

// =============================================================================
// 4. FUSED ReLU^2 + ZERO-PAD + RMSNORM + RESIDUAL + WEIGHTED REDUCE
// =============================================================================

__global__ void relu2_pad_fp16_kernel(
    const u16* __restrict__ y_up,
    u16* __restrict__ act_out,
    int top_k, int inter, int k_pad
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = top_k * k_pad;
    if (idx >= total) return;
    const int slot = idx / k_pad;
    const int col = idx % k_pad;
    if (col >= inter) {
        act_out[idx] = 0u;
        return;
    }
    float v = fp16_to_f32(y_up[slot * inter + col]);
    float r = v > 0.0f ? v * v : 0.0f;
    act_out[idx] = f32_to_fp16(r);
}

__global__ void rmsnorm_bf16_kernel(
    const u16* __restrict__ x_in,
    const u16* __restrict__ w_bf16,
    u16* __restrict__ out_bf16,
    u16* __restrict__ out_fp16,
    int hidden, float eps
) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(x_in[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += WB_SHFL_XOR_32(ss, off);
    __shared__ float warp_ss[8];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += warp_ss[w];
        warp_ss[0] = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();
    const float rstd = warp_ss[0];
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = bf16_to_f32(x_in[i]) * rstd * bf16_to_f32(w_bf16[i]);
        if (out_bf16 != nullptr) out_bf16[i] = f32_to_bf16(v);
        if (out_fp16 != nullptr) out_fp16[i] = f32_to_fp16(v);
    }
}

__global__ void add_residual_bf16_kernel(
    u16* __restrict__ h_bf16,
    const u16* __restrict__ d_bf16,
    int n, int d_is_fp16
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = bf16_to_f32(h_bf16[i]);
    float b = d_is_fp16 ? fp16_to_f32(d_bf16[i]) : bf16_to_f32(d_bf16[i]);
    h_bf16[i] = f32_to_bf16(a + b);
}

__global__ void moe_weighted_add_shared_bf16_kernel(
    u16* __restrict__ h_bf16,
    const u16* __restrict__ y_dn,
    const float* __restrict__ topk_w,
    const u16* __restrict__ y_sh,
    int top_k, int hidden, int sh_is_fp16
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc = fmaf(topk_w[k], fp16_to_f32(y_dn[k * hidden + col]), acc);
    }
    float sh = sh_is_fp16 ? fp16_to_f32(y_sh[col]) : bf16_to_f32(y_sh[col]);
    h_bf16[col] = f32_to_bf16(bf16_to_f32(h_bf16[col]) + acc + sh);
}

__global__ void relu2_bf16_inplace_kernel(u16* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = bf16_to_f32(x[i]);
    x[i] = f32_to_bf16(v > 0.0f ? v * v : 0.0f);
}

// =============================================================================
// 5. FUSED TOP-K ROUTER (Supports up to 512 experts, CUDA + AMD HIP portable!)
// =============================================================================

__global__ void router_gemv_sigmoid_kernel(
    const u16* __restrict__ x_bf16,
    const float* __restrict__ w_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ scores_f32,
    float* __restrict__ choice_f32,
    int n_experts, int hidden
) {
    const int e = blockIdx.x;
    if (e >= n_experts) return;
    const int tid = threadIdx.x;
    const float* we = w_f32 + (size_t)e * hidden;

    float acc = 0.0f;
    const int n4 = hidden >> 2;
    const float4* we4 = reinterpret_cast<const float4*>(we);
    const uint2* x4 = reinterpret_cast<const uint2*>(x_bf16);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 wv = we4[i];
        const uint2 xv = x4[i];
        acc = fmaf(wv.x, bf16_to_f32((u16)(xv.x & 0xffffu)), acc);
        acc = fmaf(wv.y, bf16_to_f32((u16)(xv.x >> 16)), acc);
        acc = fmaf(wv.z, bf16_to_f32((u16)(xv.y & 0xffffu)), acc);
        acc = fmaf(wv.w, bf16_to_f32((u16)(xv.y >> 16)), acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += WB_SHFL_XOR_32(acc, off);
    __shared__ float ws[4];
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = ws[0] + ws[1] + ws[2] + ws[3];
        float s = 1.0f / (1.0f + expf(-tot));
        scores_f32[e] = s;
        choice_f32[e] = s + bias_f32[e];
    }
}

__global__ void router_topk_select_kernel(
    const float* __restrict__ scores_f32,
    const float* __restrict__ choice_f32,
    i64* __restrict__ top_idx,
    float* __restrict__ top_w,
    int n_experts, int top_k, int norm_prob, float scale
) {
    const int tid = threadIdx.x;
    __shared__ float s_val[512];
    __shared__ float s_raw[512];
    __shared__ int   s_best_idx[16];
    __shared__ float s_best_val[16];

    for (int i = tid; i < n_experts; i += blockDim.x) {
        s_val[i] = choice_f32[i];
        s_raw[i] = scores_f32[i];
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float v = -1e30f;
        int idx = 0;
        for (int i = tid; i < n_experts; i += blockDim.x) {
            float ci = s_val[i];
            if (ci > v || (ci == v && i < idx)) { v = ci; idx = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = WB_SHFL_XOR_32(v, off);
            int oi = WB_SHFL_XOR_32(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) { s_best_val[warp] = v; s_best_idx[warp] = idx; }
        __syncthreads();
        if (tid == 0) {
            int nw = (blockDim.x + 31) >> 5;
            float bv = s_best_val[0]; int bi = s_best_idx[0];
            for (int w = 1; w < nw; ++w) {
                if (s_best_val[w] > bv || (s_best_val[w] == bv && s_best_idx[w] < bi)) {
                    bv = s_best_val[w]; bi = s_best_idx[w];
                }
            }
            top_idx[k] = (i64)bi;
            float rw = s_raw[bi];
            top_w[k] = rw;
            w_sum += rw;
            s_val[bi] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (norm_prob) {
            float inv = scale / (w_sum + 1e-20f);
            for (int k = 0; k < top_k; ++k) top_w[k] *= inv;
        } else {
            for (int k = 0; k < top_k; ++k) top_w[k] *= scale;
        }
    }
}

extern "C" {

void launch_mamba2_step_fused_bf16(
    const u16* proj_bf16,
    u16* conv_state_bf16,
    const u16* conv_w_bf16,
    const u16* conv_b_bf16,
    float* conv_out_f32,
    float* ssm_state_f32,
    const float* A_log_f32,
    const float* D_f32,
    const float* dt_bias_f32,
    float* y_gated_f32,
    const u16* norm_w_bf16,
    u16* out_bf16,
    int num_heads, int head_dim, int n_groups, int state_size,
    float dt_min, float dt_max, float eps, void* stream_ptr
) {
    wb_stream_t st = (wb_stream_t)stream_ptr;
    const int inter = num_heads * head_dim;
    const int conv_dim = inter + 2 * n_groups * state_size;
    mamba2_conv1d_step_kernel<<<(conv_dim + 255) / 256, 256, 0, st>>>(
        proj_bf16, conv_state_bf16, conv_w_bf16, conv_b_bf16, conv_out_f32, inter, conv_dim
    );
    mamba2_ssm_step_kernel<<<num_heads, head_dim, (size_t)2 * state_size * sizeof(float), st>>>(
        proj_bf16, conv_out_f32, ssm_state_f32, A_log_f32, D_f32, dt_bias_f32, y_gated_f32,
        num_heads, head_dim, n_groups, state_size, conv_dim, dt_min, dt_max
    );
    mamba2_grouped_rmsnorm_kernel<<<n_groups, 256, 0, st>>>(
        y_gated_f32, norm_w_bf16, out_bf16, inter / n_groups, eps
    );
}

void launch_gqa_nope_decode_b1_bf16(
    const u16* q_in, const u16* k_in, const u16* v_in,
    u16* k_cache, u16* v_cache, const i64* cur_pos, u16* out_bf16,
    int n_q, int n_kv, int max_seq, int hd, float scale, void* stream_ptr
) {
    wb_stream_t st = (wb_stream_t)stream_ptr;
    const int kv_tot = n_kv * hd;
    gqa_nope_kv_write_kernel<<<(kv_tot + 255) / 256, 256, 0, st>>>(
        k_in, v_in, k_cache, v_cache, cur_pos, n_kv, max_seq, hd
    );
    gqa_nope_decode_b1_kernel<<<n_q, hd, 0, st>>>(
        q_in, k_cache, v_cache, cur_pos, out_bf16, n_q, n_kv, max_seq, hd, scale
    );
}

void launch_h4_moe_b1_fp16(
    const uint4* qt_all, const u16* sc_all, const u32* x_fp16x2,
    const i64* top_k_idx, u16* y_fp16,
    int rows, int k, int top_k, int x_batched, void* stream_ptr
) {
    ensure_nemo_init();
    wb_stream_t st = (wb_stream_t)stream_ptr;
    const int total_tasks = top_k * (rows >> 4);
    int grid = (total_tasks + 7) / 8;
    const int max_grid = 2 * g_nemo_mps;
    if (grid > max_grid) grid = max_grid;
    if (grid < 1) grid = 1;
    h4_moe_b1_fp16_kernel<<<grid, 256, 0, st>>>(
        qt_all, sc_all, x_fp16x2, top_k_idx, y_fp16, rows, k, top_k, x_batched
    );
}

void launch_relu2_pad_fp16(
    const u16* y_up, u16* act_out, int top_k, int inter, int k_pad, void* stream_ptr
) {
    const int tot = top_k * k_pad;
    relu2_pad_fp16_kernel<<<(tot + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(
        y_up, act_out, top_k, inter, k_pad
    );
}

void launch_rmsnorm_bf16_dual(
    const u16* x_in, const u16* w_bf16, u16* out_bf16, u16* out_fp16,
    int hidden, float eps, void* stream_ptr
) {
    rmsnorm_bf16_kernel<<<1, 256, 0, (wb_stream_t)stream_ptr>>>(
        x_in, w_bf16, out_bf16, out_fp16, hidden, eps
    );
}

void launch_add_residual_bf16(u16* h_bf16, const u16* d_bf16, int n, int d_is_fp16, void* stream_ptr) {
    add_residual_bf16_kernel<<<(n + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(
        h_bf16, d_bf16, n, d_is_fp16
    );
}

void launch_moe_weighted_add_shared_bf16(
    u16* h_bf16, const u16* y_dn, const float* topk_w, const u16* y_sh,
    int top_k, int hidden, int sh_is_fp16, void* stream_ptr
) {
    moe_weighted_add_shared_bf16_kernel<<<(hidden + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(
        h_bf16, y_dn, topk_w, y_sh, top_k, hidden, sh_is_fp16
    );
}

void launch_relu2_bf16_inplace(u16* x, int n, void* stream_ptr) {
    relu2_bf16_inplace_kernel<<<(n + 255) / 256, 256, 0, (wb_stream_t)stream_ptr>>>(x, n);
}

void launch_nemotron_router_topk_bf16(
    const u16* x_bf16, const float* w_f32, const float* bias_f32,
    float* scores_f32, float* choice_f32, i64* top_idx, float* top_w,
    int n_experts, int hidden, int top_k, int norm_prob, float scale, void* stream_ptr
) {
    wb_stream_t st = (wb_stream_t)stream_ptr;
    router_gemv_sigmoid_kernel<<<n_experts, 128, 0, st>>>(x_bf16, w_f32, bias_f32, scores_f32, choice_f32, n_experts, hidden);
    int bsz = n_experts <= 128 ? 128 : 256;
    router_topk_select_kernel<<<1, bsz, 0, st>>>(scores_f32, choice_f32, top_idx, top_w, n_experts, top_k, norm_prob, scale);
}

} // extern "C"
