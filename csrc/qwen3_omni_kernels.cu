#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ==============================================================================
// WarpBit Qwen3-Omni-30B-A3B 0-LUT CUDA Inference Kernels
//   Supports:
//     - Thinker 48L x 128 Experts (hidden=2048, inter=768, topk=8): T1.5-1024S (BITS=3, 6 u32/grp)
//     - Talker  20L x 128 Experts (hidden=1024, inter=384, topk=6): T2.0-1024S (BITS=4, 8 u32/grp)
//     - H4-G128 Bank-Free uint4 GEMV (decode M<=6) + Fast Dequant (prefill M>6) + H4 Embed
//     - Warp-Register FWHT-128 (zero SMEM)
// ==============================================================================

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

// ==============================================================================
// 1. WARP-REGISTER FWHT-128
// ==============================================================================
__global__ void fwht128_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ x_out,
    int total_groups
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_id >= total_groups) return;
    int lane = threadIdx.x & 31;

    const __nv_bfloat162* xg2 = reinterpret_cast<const __nv_bfloat162*>(x_in + (size_t)warp_id * 128);
    __nv_bfloat162* yg2 = reinterpret_cast<__nv_bfloat162*>(x_out + (size_t)warp_id * 128);

    float2 p01 = __bfloat1622float2(xg2[lane * 2 + 0]);
    float2 p23 = __bfloat1622float2(xg2[lane * 2 + 1]);
    float v0 = p01.x, v1 = p01.y, v2 = p23.x, v3 = p23.y;

    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        float q0 = __shfl_xor_sync(0xffffffff, v0, mask);
        float q1 = __shfl_xor_sync(0xffffffff, v1, mask);
        float q2 = __shfl_xor_sync(0xffffffff, v2, mask);
        float q3 = __shfl_xor_sync(0xffffffff, v3, mask);
        v0 = q0 + sign * v0;
        v1 = q1 + sign * v1;
        v2 = q2 + sign * v2;
        v3 = q3 + sign * v3;
    }

    constexpr float inv_s = 0.08838834764831845f;
    yg2[lane * 2 + 0] = __floats2bfloat162_rn(v0 * inv_s, v1 * inv_s);
    yg2[lane * 2 + 1] = __floats2bfloat162_rn(v2 * inv_s, v3 * inv_s);
}

// ==============================================================================
// 2. H4-G128 GEMV (M=1..6 bank-free uint4 SMEM) + FAST DEQUANT (M>6) + EMBED
// ==============================================================================
template <int M_VAL>
__global__ void gemv_h4_g128_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const uint32_t* __restrict__ packed_q,
    const half* __restrict__ scales,
    __nv_bfloat16* __restrict__ y_out,
    int N, int K
) {
    extern __shared__ uint4 s_xu4[];
    int tid = threadIdx.x;
    int k8 = K >> 3;
    int tot_u4 = M_VAL * k8;
    const uint4* gxu4 = reinterpret_cast<const uint4*>(x_in);
    for (int i = tid; i < tot_u4; i += 256) s_xu4[i] = gxu4[i];
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31, row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    int G_row = K >> 7, total_words = G_row << 4;
    const uint32_t* row_pq = packed_q + (size_t)row * total_words;
    const half* row_sc = scales + (size_t)row * G_row;

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int w_idx = lane; w_idx < total_words; w_idx += 32) {
        int g = w_idx >> 4;
        uint32_t word = row_pq[w_idx];
        float sc = __half2float(row_sc[g]);
        float q0 = (float)((int)( word        & 0xFu) - 8) * sc;
        float q1 = (float)((int)((word >>  4) & 0xFu) - 8) * sc;
        float q2 = (float)((int)((word >>  8) & 0xFu) - 8) * sc;
        float q3 = (float)((int)((word >> 12) & 0xFu) - 8) * sc;
        float q4 = (float)((int)((word >> 16) & 0xFu) - 8) * sc;
        float q5 = (float)((int)((word >> 20) & 0xFu) - 8) * sc;
        float q6 = (float)((int)((word >> 24) & 0xFu) - 8) * sc;
        float q7 = (float)((int)((word >> 28) & 0xFu) - 8) * sc;

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 xv = s_xu4[m * k8 + w_idx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 f0 = __bfloat1622float2(xp[0]), f1 = __bfloat1622float2(xp[1]);
            float2 f2 = __bfloat1622float2(xp[2]), f3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(q0, f0.x, acc[m]); acc[m] = fmaf(q1, f0.y, acc[m]);
            acc[m] = fmaf(q2, f1.x, acc[m]); acc[m] = fmaf(q3, f1.y, acc[m]);
            acc[m] = fmaf(q4, f2.x, acc[m]); acc[m] = fmaf(q5, f2.y, acc[m]);
            acc[m] = fmaf(q6, f3.x, acc[m]); acc[m] = fmaf(q7, f3.y, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
        if (lane == 0) y_out[(size_t)m * N + row] = __float2bfloat16(acc[m]);
    }
}

__global__ void dequant_h4_g128_bf16_kernel(
    const uint32_t* __restrict__ packed_q,
    const half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_w,
    int total_words
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;
    int g = idx >> 4;
    float sc = __half2float(scales[g]);
    uint32_t word = packed_q[idx];
    __nv_bfloat162* og2 = reinterpret_cast<__nv_bfloat162*>(out_w + (size_t)idx * 8);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float q0 = (float)((int)((word >> (j * 8)) & 0xFu) - 8) * sc;
        float q1 = (float)((int)((word >> (j * 8 + 4)) & 0xFu) - 8) * sc;
        og2[j] = __floats2bfloat162_rn(q0, q1);
    }
}

__global__ void embed_h4_g128_bf16_kernel(
    const int64_t* __restrict__ ids,
    const uint32_t* __restrict__ packed_q,
    const half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int L, int G_row
) {
    int tok_i = blockIdx.x;
    if (tok_i >= L) return;
    int64_t row = ids[tok_i];
    int total_words = G_row * 16;
    for (int idx = threadIdx.x; idx < total_words; idx += blockDim.x) {
        int g = idx >> 4, w = idx & 15;
        size_t g_idx = (size_t)row * G_row + g;
        float sc = __half2float(scales[g_idx]);
        uint32_t word = packed_q[g_idx * 16 + w];
        __nv_bfloat162* og2 = reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok_i * (G_row * 128) + g * 128 + w * 8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0 = (float)((int)((word >> (j * 8)) & 0xFu) - 8) * sc;
            float q1 = (float)((int)((word >> (j * 8 + 4)) & 0xFu) - 8) * sc;
            og2[j] = __floats2bfloat162_rn(q0, q1);
        }
    }
}

// ==============================================================================
// 3. FUSED 0-LUT 1024-STATE MoE KERNELS FOR T1.5 (BITS=3) AND T2.0 (BITS=4)
// ==============================================================================
template <int BITS>
__device__ __forceinline__ float dot_group_1024s_0lut(
    const uint32_t* __restrict__ g_words,
    int s,
    const __nv_bfloat162* __restrict__ xg2
) {
    float g_acc = 0.0f;
    if constexpr (BITS == 3) {
        // 6 uint32 words = 192 bits = 64 x 3-bit symbols!
        uint32_t w0 = g_words[0], w1 = g_words[1], w2 = g_words[2];
        uint32_t w3 = g_words[3], w4 = g_words[4], w5 = g_words[5];
        uint32_t ws[6] = {w0, w1, w2, w3, w4, w5};
        #pragma unroll
        for (int t = 0; t < 64; ++t) {
            int bp = t * 3;
            int wi = bp >> 5;
            int sh = bp & 31;
            uint32_t u = ws[wi] >> sh;
            if (sh > 29) u |= (ws[wi + 1] << (32 - sh));
            u &= 7u;
            uint32_t eid = ((uint32_t)s << 3) | u;
            float2 xf = __bfloat1622float2(xg2[t]);
            g_acc = fmaf((float)dec_gauss_i8(eid), xf.x, g_acc);
            g_acc = fmaf((float)dec_gauss_i8(eid ^ 0x7F5u), xf.y, g_acc);
            s = nl_mix_u10(s) ^ (int)u;
        }
    } else {
        // BITS == 4: 8 uint32 words = 256 bits = 64 x 4-bit symbols (2 coalesced uint4 loads!)
        uint4 v0 = reinterpret_cast<const uint4*>(g_words)[0];
        uint4 v1 = reinterpret_cast<const uint4*>(g_words)[1];
        uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        int t = 0;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t word = ws[wi];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t u = (word >> (j * 4)) & 15u;
                uint32_t eid = ((uint32_t)s << 4) | u;
                float2 xf = __bfloat1622float2(xg2[t]);
                g_acc = fmaf((float)dec_gauss_i8(eid), xf.x, g_acc);
                g_acc = fmaf((float)dec_gauss_i8(eid ^ 0x7F5u), xf.y, g_acc);
                s = nl_mix_u10(s) ^ (int)u;
                ++t;
            }
        }
    }
    return g_acc;
}

template <int BITS>
__global__ void moe_gate_up_silu_1024s_0lut_kernel(
    const __nv_bfloat16* __restrict__ x_had,   // [M, K_in]
    const int64_t* __restrict__ topk_ids,      // [M, top_k]
    const uint32_t* __restrict__ packed_u,     // [E, 2*inter, G_row, WORDS]
    const int16_t* __restrict__ init_s0,       // [E, 2*inter, G_row]
    const half* __restrict__ scales,           // [E, 2*inter, G_row]
    __nv_bfloat16* __restrict__ inter_out,     // [M, top_k, inter]
    int M, int top_k, int inter, int K_in
) {
    constexpr int WORDS = (BITS == 3) ? 6 : 8;
    int tid = threadIdx.x, warp_in_blk = tid >> 5, lane = tid & 31;
    int is_up = lane >> 4, sub_lane = lane & 15, G_row = K_in >> 7;
    int total_warps = gridDim.x * 8, global_warp = blockIdx.x * 8 + warp_in_blk;
    int total_tasks = M * top_k * inter;

    for (int task = global_warp; task < total_tasks; task += total_warps) {
        int mk = task / inter, r = task - mk * inter, m = mk / top_k;
        int expert_id = (int)topk_ids[mk], row = r + is_up * inter;
        const __nv_bfloat16* xm = x_had + (size_t)m * K_in;
        size_t row_g_base = ((size_t)expert_id * (2 * inter) + row) * G_row;

        float acc = 0.0f;
        for (int g = sub_lane; g < G_row; g += 16) {
            size_t g_idx = row_g_base + g;
            int s = (int)init_s0[g_idx];
            float sc = __half2float(scales[g_idx]) * INV_SQRT_85;
            const uint32_t* gw = packed_u + g_idx * WORDS;
            const __nv_bfloat162* xg2 = reinterpret_cast<const __nv_bfloat162*>(xm + (size_t)g * 128);
            float g_acc = dot_group_1024s_0lut<BITS>(gw, s, xg2);
            acc = fmaf(g_acc, sc, acc);
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset, 16);
        float up_val = __shfl_sync(0xffffffff, acc, 16);
        if (lane == 0) inter_out[(size_t)mk * inter + r] = __float2bfloat16((acc / (1.0f + __expf(-acc))) * up_val);
    }
}

template <int BITS>
__global__ void moe_down_reduce_1024s_0lut_kernel(
    const __nv_bfloat16* __restrict__ inter_had, // [M, top_k, inter]
    const int64_t* __restrict__ topk_ids,        // [M, top_k]
    const __nv_bfloat16* __restrict__ topk_w,    // [M, top_k]
    const uint32_t* __restrict__ packed_u,       // [E, H, G_row, WORDS]
    const int16_t* __restrict__ init_s0,         // [E, H, G_row]
    const half* __restrict__ scales,             // [E, H, G_row]
    __nv_bfloat16* __restrict__ y_out,           // [M, H]
    int M, int top_k, int H, int inter
) {
    constexpr int WORDS = (BITS == 3) ? 6 : 8;
    int tid = threadIdx.x, warp_in_blk = tid >> 5, lane = tid & 31;
    int G_row = inter >> 7;        // 6 for Thinker (768), 3 for Talker (384)
    int total_work = top_k * G_row; // 48 for Thinker (8*6), 18 for Talker (6*3)
    int total_warps = gridDim.x * 8, global_warp = blockIdx.x * 8 + warp_in_blk;
    int total_tasks = M * H;

    for (int task = global_warp; task < total_tasks; task += total_warps) {
        int m = task / H, row = task - m * H;
        float acc = 0.0f;
        for (int work = lane; work < total_work; work += 32) {
            int k_slot = work / G_row, g = work - k_slot * G_row;
            int mk = m * top_k + k_slot;
            int expert_id = (int)topk_ids[mk];
            float rw = __bfloat162float(topk_w[mk]);
            size_t g_idx = ((size_t)expert_id * H + row) * G_row + g;
            int s = (int)init_s0[g_idx];
            float sc = __half2float(scales[g_idx]) * (INV_SQRT_85 * rw);
            const uint32_t* gw = packed_u + g_idx * WORDS;
            const __nv_bfloat162* xg2 = reinterpret_cast<const __nv_bfloat162*>(inter_had + ((size_t)mk * inter + g * 128));
            float g_acc = dot_group_1024s_0lut<BITS>(gw, s, xg2);
            acc = fmaf(g_acc, sc, acc);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffff, acc, offset);
        if (lane == 0) y_out[(size_t)m * H + row] = __float2bfloat16(acc);
    }
}

// ==============================================================================
// C++ / PYBIND11 WRAPPERS
// ==============================================================================
static int g_num_sms = 28;
static bool g_inited = false;

static void ensure_init() {
    if (g_inited) return;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    g_num_sms = prop.multiProcessorCount;
    int smem96 = 98304;
    cudaFuncSetAttribute(gemv_h4_g128_bf16_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem96);
    cudaFuncSetAttribute(gemv_h4_g128_bf16_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem96);
    g_inited = true;
}

torch::Tensor fwht128_bf16(torch::Tensor x) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int total_groups = (int)(x.numel() / 128);
    auto y = torch::empty_like(x);
    fwht128_bf16_kernel<<<(total_groups + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()), total_groups
    );
    return y;
}

torch::Tensor gemv_h4_g128_bf16(torch::Tensor x_in, torch::Tensor packed_q, torch::Tensor scales) {
    ensure_init();
    auto stream = at::cuda::getCurrentCUDAStream();
    int M = (int)x_in.size(0), K = (int)x_in.size(1), N = (int)packed_q.size(0);
    auto y = torch::empty({M, N}, x_in.options());
    int smem = M * K * 2;
    int blocks = (N + 7) / 8;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>());
    const auto* qp = reinterpret_cast<const uint32_t*>(packed_q.data_ptr<int32_t>());
    const auto* sp = reinterpret_cast<const half*>(scales.data_ptr<at::Half>());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    if (M == 1)      gemv_h4_g128_bf16_kernel<1><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else if (M == 2) gemv_h4_g128_bf16_kernel<2><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else if (M == 3) gemv_h4_g128_bf16_kernel<3><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else if (M == 4) gemv_h4_g128_bf16_kernel<4><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else if (M == 5) gemv_h4_g128_bf16_kernel<5><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else if (M == 6) gemv_h4_g128_bf16_kernel<6><<<blocks, 256, smem, stream>>>(xp, qp, sp, yp, N, K);
    else TORCH_CHECK(false, "gemv_h4_g128_bf16 supports M<=6; use dequant_h4_g128_bf16 + F.linear for M>6");
    return y;
}

torch::Tensor dequant_h4_g128_bf16(torch::Tensor packed_q, torch::Tensor scales) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int N = (int)packed_q.size(0), total_w = (int)packed_q.numel();
    int K = (int)scales.size(1) * 128;
    auto out = torch::empty({N, K}, packed_q.options().dtype(torch::kBFloat16));
    dequant_h4_g128_bf16_kernel<<<(total_w + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(packed_q.data_ptr<int32_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), total_w
    );
    return out;
}

torch::Tensor embed_h4_g128_bf16(torch::Tensor ids, torch::Tensor packed_q, torch::Tensor scales) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto flat_ids = ids.reshape(-1).to(torch::kInt64).contiguous();
    int L = (int)flat_ids.size(0), G_row = (int)scales.size(1);
    auto out = torch::empty({L, G_row * 128}, packed_q.options().dtype(torch::kBFloat16));
    if (L > 0) {
        embed_h4_g128_bf16_kernel<<<L, 256, 0, stream>>>(
            flat_ids.data_ptr<int64_t>(),
            reinterpret_cast<const uint32_t*>(packed_q.data_ptr<int32_t>()),
            reinterpret_cast<const half*>(scales.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), L, G_row
        );
    }
    auto out_shape = ids.sizes().vec();
    out_shape.push_back(G_row * 128);
    return out.view(out_shape);
}

torch::Tensor moe_forward_1024s_0lut(
    torch::Tensor x_in, torch::Tensor topk_ids, torch::Tensor topk_w,
    torch::Tensor gu_p, torch::Tensor gu_s0, torch::Tensor gu_s,
    torch::Tensor dn_p, torch::Tensor dn_s0, torch::Tensor dn_s,
    int bits
) {
    ensure_init();
    auto stream = at::cuda::getCurrentCUDAStream();
    int M = (int)x_in.size(0), K_in = (int)x_in.size(1), top_k = (int)topk_ids.size(1);
    int inter = (int)(gu_p.size(1) / 2);

    auto x_had = fwht128_bf16(x_in);
    auto inter_t = torch::empty({M, top_k, inter}, x_in.options());
    int nblks = g_num_sms * 4;

    if (bits == 3) {
        moe_gate_up_silu_1024s_0lut_kernel<3><<<nblks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_had.data_ptr<at::BFloat16>()),
            topk_ids.data_ptr<int64_t>(),
            reinterpret_cast<const uint32_t*>(gu_p.data_ptr<int32_t>()),
            gu_s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(gu_s.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(inter_t.data_ptr<at::BFloat16>()), M, top_k, inter, K_in
        );
    } else {
        moe_gate_up_silu_1024s_0lut_kernel<4><<<nblks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_had.data_ptr<at::BFloat16>()),
            topk_ids.data_ptr<int64_t>(),
            reinterpret_cast<const uint32_t*>(gu_p.data_ptr<int32_t>()),
            gu_s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(gu_s.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(inter_t.data_ptr<at::BFloat16>()), M, top_k, inter, K_in
        );
    }

    auto inter_had = fwht128_bf16(inter_t);
    auto y_out = torch::empty({M, K_in}, x_in.options());
    if (bits == 3) {
        moe_down_reduce_1024s_0lut_kernel<3><<<nblks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inter_had.data_ptr<at::BFloat16>()),
            topk_ids.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(topk_w.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint32_t*>(dn_p.data_ptr<int32_t>()),
            dn_s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(dn_s.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()), M, top_k, K_in, inter
        );
    } else {
        moe_down_reduce_1024s_0lut_kernel<4><<<nblks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inter_had.data_ptr<at::BFloat16>()),
            topk_ids.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(topk_w.data_ptr<at::BFloat16>()),
            reinterpret_cast<const uint32_t*>(dn_p.data_ptr<int32_t>()),
            dn_s0.data_ptr<int16_t>(), reinterpret_cast<const half*>(dn_s.data_ptr<at::Half>()),
            reinterpret_cast<__nv_bfloat16*>(y_out.data_ptr<at::BFloat16>()), M, top_k, K_in, inter
        );
    }
    return y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwht128_bf16", &fwht128_bf16);
    m.def("gemv_h4_g128_bf16", &gemv_h4_g128_bf16);
    m.def("dequant_h4_g128_bf16", &dequant_h4_g128_bf16);
    m.def("embed_h4_g128_bf16", &embed_h4_g128_bf16);
    m.def("moe_forward_1024s_0lut", &moe_forward_1024s_0lut);
}
