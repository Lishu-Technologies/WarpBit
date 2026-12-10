// ==============================================================================
// WarpBit v0.2 — 1024-State Zero-LUT NLFSR-Trellis 2.50-bit (T2.5-1024S)
// Standalone C-ABI CUDA Kernel Library (zero-overhead ctypes loading!)
//   - launch_viterbi_t25_1024s_fast : 2x ALU-prescaled pure-register 1024-state
//                                     32-branch Viterbi encoder (0 global tables!)
//   - launch_t25_1024s_decode_fp16  : Bit-exact 0-LUT, 0-SMEM register decoder
// ==============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr float INV_SQRT85 = 0.1084652289f;
static constexpr float SQRT85     = 9.2195444573f;

__device__ __forceinline__ int nl_mix_u10(int s) {
    int x = (s * 631 + 173) & 1023;
    x ^= (x >> 5);
    x = (x * 137 + 83) & 1023;
    x ^= (x >> 3);
    return x & 1023;
}

__device__ __forceinline__ int nl_inv_u10(int y) {
    int x = y & 1023;
    x ^= (x >> 3);
    x ^= (x >> 6);
    x = ((x - 83) * 441) & 1023;
    x ^= (x >> 5);
    x = ((x - 173) * 839) & 1023;
    return x;
}

// Raw integer 4-nibble sum in [0, 60] (exact: normalized value = (sum - 30) * INV_SQRT85)
__device__ __forceinline__ int dec_nibble_sum_i(uint32_t eid) {
    uint32_t h = (eid ^ 0x5A3C9u) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return (int)((h & 0xFu) + ((h >> 4) & 0xFu) + ((h >> 8) & 0xFu) + ((h >> 12) & 0xFu));
}

__device__ __forceinline__ float dec_gauss_nibble(uint32_t eid) {
    return ((float)dec_nibble_sum_i(eid) - 30.0f) * INV_SQRT85;
}

template <bool WEIGHTED>
__global__ void viterbi_t25_1024s_fast_kernel(
    const float* __restrict__ X_norm,       // [G, 128] normalized Hadamard weights
    const float* __restrict__ W_orig,       // [G, 128] unnormalized Hadamard weights
    const float* __restrict__ dw_in,        // [128] optional Hessian diagonal weights (mean=1)
    uint8_t* __restrict__ back_u_buf,       // [G, 64, 1024] scratch
    uint32_t* __restrict__ out_packed,      // [G, 10] exact 5-bit packed bitstream (40 B / 128w)
    int16_t* __restrict__ out_init_state,   // [G] optimal s_0 in 0..1023
    half* __restrict__ out_scale,           // [G] optimal FP16 scale
    float* __restrict__ out_q_had,          // [G, 128] reconstructed Hadamard weights (optional if nullptr)
    int G,
    int fix_zero_init
) {
    int g = blockIdx.x;
    if (g >= G) return;
    int tid = threadIdx.x;  // 256 threads -> 4 states per thread

    __shared__ float dp_a[1024];
    __shared__ float dp_b[1024];
    __shared__ float xs_s[128];   // Pre-scaled target: X_norm * SQRT85 + 30.0f!
    __shared__ float dw_s[128];
    __shared__ float q_s[128];
    __shared__ float red_num[256];
    __shared__ float red_den[256];

    if (tid < 128) {
        xs_s[tid] = X_norm[(size_t)g * 128 + tid] * SQRT85 + 30.0f;
        dw_s[tid] = WEIGHTED ? dw_in[tid] : 1.0f;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = tid + k * 256;
        dp_a[d] = (fix_zero_init && d != 0) ? 1e20f : 0.0f;
    }
    __syncthreads();

    uint8_t* back_g = back_u_buf + (size_t)g * 64 * 1024;
    float* dp_cur = dp_a;
    float* dp_nxt = dp_b;

    for (int t = 0; t < 64; ++t) {
        float x0s = xs_s[2 * t];
        float x1s = xs_s[2 * t + 1];
        float w0 = WEIGHTED ? dw_s[2 * t] : 1.0f;
        float w1 = WEIGHTED ? dw_s[2 * t + 1] : 1.0f;
        uint8_t* back_t = back_g + t * 1024;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = tid + k * 256;
            float best_c = 1e30f;
            int best_u = 0;

            #pragma unroll 8
            for (int u = 0; u < 32; ++u) {
                int src = nl_inv_u10(d ^ u);
                uint32_t eid = ((uint32_t)src << 5) | (uint32_t)u;
                float d0 = x0s - (float)dec_nibble_sum_i(eid);
                float d1 = x1s - (float)dec_nibble_sum_i(eid ^ 0x7F5u);
                float c;
                if constexpr (WEIGHTED) {
                    c = dp_cur[src] + w0 * d0 * d0 + w1 * d1 * d1;
                } else {
                    c = dp_cur[src] + d0 * d0 + d1 * d1;
                }
                if (c < best_c) {
                    best_c = c;
                    best_u = u;
                }
            }
            dp_nxt[d] = best_c;
            back_t[d] = (uint8_t)best_u;
        }
        __syncthreads();
        float* tmp = dp_cur; dp_cur = dp_nxt; dp_nxt = tmp;
    }

    // Parallel argmin across 1024 final states
    float my_best = 1e30f;
    int my_idx = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = tid + k * 256;
        float v = dp_cur[d];
        if (v < my_best) { my_best = v; my_idx = d; }
    }
    red_num[tid] = my_best;
    ((int*)red_den)[tid] = my_idx;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (red_num[tid + stride] < red_num[tid]) {
                red_num[tid] = red_num[tid + stride];
                ((int*)red_den)[tid] = ((int*)red_den)[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int cur = ((int*)red_den)[0];
        uint8_t u_seq[64];
        for (int t = 63; t >= 0; --t) {
            int u = (int)back_g[t * 1024 + cur];
            int src = nl_inv_u10(cur ^ u);
            uint32_t eid = ((uint32_t)src << 5) | (uint32_t)u;
            q_s[2 * t]     = dec_gauss_nibble(eid);
            q_s[2 * t + 1] = dec_gauss_nibble(eid ^ 0x7F5u);
            u_seq[t] = (uint8_t)u;
            cur = src;
        }
        out_init_state[g] = (int16_t)cur;

        uint32_t* dst_p = out_packed + (size_t)g * 10;
        #pragma unroll
        for (int w = 0; w < 10; ++w) dst_p[w] = 0u;
        for (int t = 0; t < 64; ++t) {
            int bit_pos = t * 5;
            int wi = bit_pos >> 5;
            int bo = bit_pos & 31;
            uint32_t val = (uint32_t)u_seq[t];
            dst_p[wi] |= (val << bo);
            if (bo > 27) {
                dst_p[wi + 1] |= (val >> (32 - bo));
            }
        }
    }
    __syncthreads();

    float num = 0.0f, den = 0.0f;
    if (tid < 128) {
        float w = W_orig[(size_t)g * 128 + tid];
        float q = q_s[tid];
        float dw = dw_s[tid];
        num = dw * w * q;
        den = dw * q * q;
    }
    red_num[tid] = num;
    red_den[tid] = den;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            red_num[tid] += red_num[tid + stride];
            red_den[tid] += red_den[tid + stride];
        }
        __syncthreads();
    }

    if (tid < 128) {
        float s_opt = red_num[0] / fmaxf(red_den[0], 1e-8f);
        half s_h = __float2half(s_opt);
        if (tid == 0) out_scale[g] = s_h;
        if (out_q_had != nullptr) {
            out_q_had[(size_t)g * 128 + tid] = q_s[tid] * __half2float(s_h);
        }
    }
}

__global__ void decode_t25_1024s_fp16_kernel(
    const uint32_t* __restrict__ packed,    // [G, 10] uint32
    const int16_t* __restrict__ init_state, // [G] int16
    const half* __restrict__ scales,        // [G] fp16
    half* __restrict__ out_had,             // [G, 128] fp16
    int G
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;

    int s = (int)init_state[g];
    float sc = __half2float(scales[g]) * INV_SQRT85;
    const uint32_t* p = packed + (size_t)g * 10;
    half* dst = out_had + (size_t)g * 128;

    uint32_t w_reg[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) w_reg[i] = p[i];

    #pragma unroll 4
    for (int t = 0; t < 64; ++t) {
        int bit_pos = t * 5;
        int wi = bit_pos >> 5;
        int bo = bit_pos & 31;
        uint32_t u = (w_reg[wi] >> bo);
        if (bo > 27) u |= (w_reg[wi + 1] << (32 - bo));
        u &= 31u;
        uint32_t eid = ((uint32_t)s << 5) | u;
        float v0 = ((float)dec_nibble_sum_i(eid) - 30.0f) * sc;
        float v1 = ((float)dec_nibble_sum_i(eid ^ 0x7F5u) - 30.0f) * sc;
        dst[2 * t]     = __float2half(v0);
        dst[2 * t + 1] = __float2half(v1);
        s = nl_mix_u10(s) ^ (int)u;
    }
}

extern "C" {

void launch_viterbi_t25_1024s_fast(
    const void* X_norm,
    const void* W_orig,
    const void* dw_in,
    int weighted,
    void* back_u_buf,
    void* out_packed,
    void* out_init_state,
    void* out_scale,
    void* out_q_had,
    int G,
    int fix_zero_init,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    if (weighted) {
        viterbi_t25_1024s_fast_kernel<true><<<G, 256, 0, stream>>>(
            (const float*)X_norm, (const float*)W_orig, (const float*)dw_in,
            (uint8_t*)back_u_buf, (uint32_t*)out_packed, (int16_t*)out_init_state,
            (half*)out_scale, (float*)out_q_had, G, fix_zero_init
        );
    } else {
        viterbi_t25_1024s_fast_kernel<false><<<G, 256, 0, stream>>>(
            (const float*)X_norm, (const float*)W_orig, (const float*)dw_in,
            (uint8_t*)back_u_buf, (uint32_t*)out_packed, (int16_t*)out_init_state,
            (half*)out_scale, (float*)out_q_had, G, fix_zero_init
        );
    }
}

void launch_t25_1024s_decode_fp16(
    const void* packed,
    const void* init_state,
    const void* scales,
    void* out_had,
    int G,
    void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int threads = 256;
    int blocks = (G + threads - 1) / threads;
    decode_t25_1024s_fp16_kernel<<<blocks, threads, 0, stream>>>(
        (const uint32_t*)packed, (const int16_t*)init_state,
        (const half*)scales, (half*)out_had, G
    );
}

}  // extern "C"
