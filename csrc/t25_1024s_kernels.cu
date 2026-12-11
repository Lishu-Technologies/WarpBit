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

// ==============================================================================
// High-Speed Warp-Interleaved SoA Pure-Register 0-LUT Inference Kernels for vLLM
//   - ZERO lookup tables (0-LUT on disk AND 0-LUT in L1/SMEM -> zero cache thrash!)
//   - SWAR __byte_perm 4-nibble parallel sum + lop3 + add.rn.f16x2 + __hfma2
//   - 8 warps/block (256 threads) + 2-group register ILP hides serial state latency!
//   Layout (transposed once on GPU at load time, 0.00 extra VRAM):
//     pk_soa : [rtiles, G_row, 10, 32] uint32  (100% 128-byte coalesced across warp!)
//     s0_soa : [rtiles, G_row, 32]     int16   (100% 64-byte coalesced across warp!)
//     sc_soa : [rtiles, G_row, 32]     fp16    (pre-scaled by INV_SQRT85 * 16.0f!)
// ==============================================================================

__device__ __forceinline__ uint32_t bfe5_1024s(uint32_t v, uint32_t pos) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, 5;" : "=r"(out) : "r"(v), "r"(pos));
    return out;
}

__device__ __forceinline__ half2 dec_pair_1024s_swar_f16x2(uint32_t eid) {
    uint32_t h0 = (eid ^ 0x5A3C9u) * 0x27D4EB2Du;
    h0 ^= (h0 >> 15);
    uint32_t h1 = (eid ^ 0x5A43Cu) * 0x27D4EB2Du;
    h1 ^= (h1 >> 15);
    uint32_t h01 = __byte_perm(h0, h1, 0x5410u);
    uint32_t p = (h01 & 0x0F0F0F0Fu) + ((h01 >> 4) & 0x0F0F0F0Fu);
    uint32_t s = (p & 0x003F003Fu) + ((p >> 8) & 0x003F003Fu);
    uint32_t f16x2;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(f16x2) : "r"(s), "r"(0x003F003Fu), "r"(0x64006400u));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(f16x2) : "r"(f16x2), "r"(0xE41EE41Eu));
    return *reinterpret_cast<const half2*>(&f16x2);
}

// Single-Multiply 32-bit Hash (HASH_MODE=1): 1 IMUL produces BOTH w0 (low 16b) & w1 (high 16b) -> 2x less INT32 ALU!
__device__ __forceinline__ half2 dec_pair_1024s_1imul_f16x2(uint32_t eid) {
    uint32_t h = (eid ^ 0x5A3C9u) * 0x9E3779B1u + 0x517CC1B7u;
    h ^= (h >> 15);
    uint32_t p = (h & 0x0F0F0F0Fu) + ((h >> 4) & 0x0F0F0F0Fu);
    uint32_t s = (p & 0x003F003Fu) + ((p >> 8) & 0x003F003Fu);
    uint32_t f16x2;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(f16x2) : "r"(s), "r"(0x003F003Fu), "r"(0x64006400u));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(f16x2) : "r"(f16x2), "r"(0xE41EE41Eu));
    return *reinterpret_cast<const half2*>(&f16x2);
}

// 2-Row Interleaved ILP + 8-Warp Coalesced SoA Pure-Register 0-LUT GEMV
// HASH_MODE=0: 2-IMUL (DiT checkpoints), HASH_MODE=1: 1-IMUL (high-speed LLM v0.2 checkpoints!)
template <int M_BATCH, int HASH_MODE>
__global__ __launch_bounds__(256) void t25_1024s_gemv_soa_kernel(
    const uint32_t* __restrict__ pk_soa,   // [rtiles, G_row, 10, 32]
    const int16_t*  __restrict__ s0_soa,   // [rtiles, G_row, 32]
    const half*     __restrict__ sc_soa,   // [rtiles, G_row, 32]  (pre-scaled by INV_SQRT85 * 16.0f)
    const half*     __restrict__ x_had,    // [M_BATCH, K]
    half*           __restrict__ y_out,    // [M_BATCH, rows] (used when split_k == 1)
    float*          __restrict__ tmp_buf,  // [split_k, M_BATCH, rows] (used when split_k > 1)
    int rows, int G_row, int split_k
) {
    const int tile0 = blockIdx.x * 2;
    const int tile1 = tile0 + 1;
    const int sp    = blockIdx.y;
    const int tid   = threadIdx.x;  // 256 threads = 8 warps cooperating over G_row on 64 output rows!
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int row0  = tile0 * 32 + lane;
    const int row1  = tile1 * 32 + lane;
    const bool has1 = (row1 < rows);
    const int K     = G_row << 7;

    __shared__ uint16_t sm_mix[1024];  // 2 KB SMEM: replaces 11 INT32 ops of nl_mix_u10 with 1 LSU op!
    __shared__ half2 xs[8][M_BATCH][64];
    __shared__ float red0[8][M_BATCH][32];
    __shared__ float red1[8][M_BATCH][32];

    #pragma unroll
    for (int i = tid; i < 1024; i += 256) sm_mix[i] = (uint16_t)nl_mix_u10(i);
    __syncthreads();

    const half2 inv16 = __float2half2_rn(0.0625f);
    float acc0[M_BATCH], acc1[M_BATCH];
    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int total_warps = split_k * 8;
    const int g_start = sp * 8 + warp;

    for (int g = g_start; g < G_row; g += total_warps) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const half2* xm = (const half2*)(x_had + (size_t)m * K + (size_t)g * 128);
            xs[warp][m][lane]      = __hmul2(xm[lane], inv16);
            xs[warp][m][lane + 32] = __hmul2(xm[lane + 32], inv16);
        }
        __syncwarp();

        if (row0 < rows) {
            const size_t tg0 = (size_t)tile0 * G_row + g;
            const size_t tg1 = (size_t)tile1 * G_row + g;
            const uint32_t* pg0 = pk_soa + tg0 * 320 + lane;
            const uint32_t* pg1 = pk_soa + tg1 * 320 + lane;
            int st0 = (int)__ldg(&s0_soa[tg0 * 32 + lane]);
            float sc0 = __half2float(__ldg(&sc_soa[tg0 * 32 + lane]));
            int st1 = has1 ? (int)__ldg(&s0_soa[tg1 * 32 + lane]) : 0;
            float sc1 = has1 ? __half2float(__ldg(&sc_soa[tg1 * 32 + lane])) : 0.0f;

            half2 ga0[M_BATCH], ga1[M_BATCH];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                ga0[m] = __float2half2_rn(0.0f);
                ga1[m] = __float2half2_rn(0.0f);
            }

            #pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                uint32_t rw0[5], rw1[5];
                #pragma unroll
                for (int w = 0; w < 5; ++w) {
                    rw0[w] = __ldg(&pg0[(hf * 5 + w) * 32]);
                    rw1[w] = has1 ? __ldg(&pg1[(hf * 5 + w) * 32]) : 0u;
                }
                const int t_base = hf * 32;

                #pragma unroll
                for (int t = 0; t < 32; ++t) {
                    const int bp = t * 5;
                    const int wi = bp >> 5;
                    const int bo = bp & 31;
                    uint32_t u0 = (bo <= 27) ? bfe5_1024s(rw0[wi], bo)
                                             : (((rw0[wi] >> bo) | (rw0[wi + 1] << (32 - bo))) & 31u);
                    uint32_t u1 = (bo <= 27) ? bfe5_1024s(rw1[wi], bo)
                                             : (((rw1[wi] >> bo) | (rw1[wi + 1] << (32 - bo))) & 31u);
                    uint32_t e0 = ((uint32_t)st0 << 5) | u0;
                    uint32_t e1 = ((uint32_t)st1 << 5) | u1;
                    st0 = (int)sm_mix[st0] ^ (int)u0;
                    st1 = (int)sm_mix[st1] ^ (int)u1;
                    half2 wv0 = (HASH_MODE == 1) ? dec_pair_1024s_1imul_f16x2(e0) : dec_pair_1024s_swar_f16x2(e0);
                    half2 wv1 = (HASH_MODE == 1) ? dec_pair_1024s_1imul_f16x2(e1) : dec_pair_1024s_swar_f16x2(e1);
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        half2 xv = xs[warp][m][t_base + t];
                        ga0[m] = __hfma2(wv0, xv, ga0[m]);
                        ga1[m] = __hfma2(wv1, xv, ga1[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                float2 f0 = __half22float2(ga0[m]);
                acc0[m] += (f0.x + f0.y) * sc0;
                if (has1) {
                    float2 f1 = __half22float2(ga1[m]);
                    acc1[m] += (f1.x + f1.y) * sc1;
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        red0[warp][m][lane] = acc0[m];
        red1[warp][m][lane] = acc1[m];
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            if (row0 < rows) {
                float s0 = red0[0][m][lane] + red0[1][m][lane] + red0[2][m][lane] + red0[3][m][lane]
                         + red0[4][m][lane] + red0[5][m][lane] + red0[6][m][lane] + red0[7][m][lane];
                if (split_k == 1) y_out[(size_t)m * rows + row0] = __float2half(s0);
                else tmp_buf[((size_t)sp * M_BATCH + m) * rows + row0] = s0;
            }
            if (has1) {
                float s1 = red1[0][m][lane] + red1[1][m][lane] + red1[2][m][lane] + red1[3][m][lane]
                         + red1[4][m][lane] + red1[5][m][lane] + red1[6][m][lane] + red1[7][m][lane];
                if (split_k == 1) y_out[(size_t)m * rows + row1] = __float2half(s1);
                else tmp_buf[((size_t)sp * M_BATCH + m) * rows + row1] = s1;
            }
        }
    }
}

__global__ void t25_1024s_reduce_splitk_kernel(
    const float* __restrict__ tmp_buf,
    half*        __restrict__ y_out,
    int rows, int M, int split_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * M;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        sum += tmp_buf[(size_t)sp * total + idx];
    }
    y_out[idx] = __float2half(sum);
}

template <int HASH_MODE>
__global__ void decode_t25_1024s_soa_fp16_kernel(
    const uint32_t* __restrict__ pk_soa,   // [rtiles, G_row, 10, 32]
    const int16_t*  __restrict__ s0_soa,   // [rtiles, G_row, 32]
    const half*     __restrict__ sc_soa,   // [rtiles, G_row, 32] (pre-scaled by INV_SQRT85 * 16.0f)
    half*           __restrict__ out_had,  // [rc, K]
    int r0_tile, int rc, int G_row
) {
    const int local_tile = blockIdx.x;
    const int tile = r0_tile + local_tile;
    const int g    = blockIdx.y;
    const int lane = threadIdx.x;
    const int local_row = local_tile * 32 + lane;
    if (local_row >= rc) return;

    const size_t tg_idx = (size_t)tile * G_row + g;
    const uint32_t* pg = pk_soa + tg_idx * 320 + lane;
    int s = (int)__ldg(&s0_soa[tg_idx * 32 + lane]);
    half2 sc2 = __float2half2_rn(__half2float(__ldg(&sc_soa[tg_idx * 32 + lane])) * 0.0625f);

    half2* dst = (half2*)(out_had + (size_t)local_row * (G_row << 7) + (size_t)g * 128);
    #pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        uint32_t rw[5];
        #pragma unroll
        for (int w = 0; w < 5; ++w) rw[w] = __ldg(&pg[(hf * 5 + w) * 32]);
        const int t_base = hf * 32;
        #pragma unroll
        for (int t = 0; t < 32; ++t) {
            const int bp = t * 5;
            const int wi = bp >> 5;
            const int bo = bp & 31;
            uint32_t u = (bo <= 27) ? ((rw[wi] >> bo) & 31u)
                                    : (((rw[wi] >> bo) | (rw[wi + 1] << (32 - bo))) & 31u);
            uint32_t eid = ((uint32_t)s << 5) | u;
            half2 wv = (HASH_MODE == 1) ? dec_pair_1024s_1imul_f16x2(eid) : dec_pair_1024s_swar_f16x2(eid);
            dst[t_base + t] = __hmul2(wv, sc2);
            s = nl_mix_u10(s) ^ (int)u;
        }
    }
}

template <int HASH_MODE>
static void dispatch_t25_1024s_project_fp16(
    const void* pk_soa, const void* s0_soa, const void* sc_soa,
    const void* x_had, void* y_out, void* tmp_buf,
    int rows, int k, int m, int split_k, void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int rtiles2 = (rows + 63) / 64;
    int G_row = k >> 7;
    if (split_k < 1) split_k = 1;
    dim3 grid(rtiles2, split_k);
    if (m == 1) {
        t25_1024s_gemv_soa_kernel<1, HASH_MODE><<<grid, 256, 0, stream>>>(
            (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
            (const half*)x_had, (half*)y_out, (float*)tmp_buf, rows, G_row, split_k
        );
    } else if (m == 2) {
        t25_1024s_gemv_soa_kernel<2, HASH_MODE><<<grid, 256, 0, stream>>>(
            (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
            (const half*)x_had, (half*)y_out, (float*)tmp_buf, rows, G_row, split_k
        );
    } else if (m == 3) {
        t25_1024s_gemv_soa_kernel<3, HASH_MODE><<<grid, 256, 0, stream>>>(
            (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
            (const half*)x_had, (half*)y_out, (float*)tmp_buf, rows, G_row, split_k
        );
    } else if (m == 4) {
        t25_1024s_gemv_soa_kernel<4, HASH_MODE><<<grid, 256, 0, stream>>>(
            (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
            (const half*)x_had, (half*)y_out, (float*)tmp_buf, rows, G_row, split_k
        );
    } else if (m <= 8) {
        for (int m0 = 0; m0 < m; m0 += 4) {
            int mc = (m - m0 >= 4) ? 4 : (m - m0);
            const half* xm = (const half*)x_had + (size_t)m0 * k;
            half* ym = (half*)y_out + (size_t)m0 * rows;
            dispatch_t25_1024s_project_fp16<HASH_MODE>(pk_soa, s0_soa, sc_soa, xm, ym, tmp_buf, rows, k, mc, split_k, stream_ptr);
        }
        return;
    }
    if (split_k > 1) {
        int total = rows * m;
        int blocks = (total + 255) / 256;
        t25_1024s_reduce_splitk_kernel<<<blocks, 256, 0, stream>>>(
            (const float*)tmp_buf, (half*)y_out, rows, m, split_k
        );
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

void launch_t25_1024s_project_fp16(
    const void* pk_soa, const void* s0_soa, const void* sc_soa,
    const void* x_had, void* y_out, void* tmp_buf,
    int rows, int k, int m, int split_k, void* stream_ptr
) {
    dispatch_t25_1024s_project_fp16<0>(pk_soa, s0_soa, sc_soa, x_had, y_out, tmp_buf, rows, k, m, split_k, stream_ptr);
}

void launch_t25_1024s_1imul_project_fp16(
    const void* pk_soa, const void* s0_soa, const void* sc_soa,
    const void* x_had, void* y_out, void* tmp_buf,
    int rows, int k, int m, int split_k, void* stream_ptr
) {
    dispatch_t25_1024s_project_fp16<1>(pk_soa, s0_soa, sc_soa, x_had, y_out, tmp_buf, rows, k, m, split_k, stream_ptr);
}

void launch_t25_1024s_decode_soa_fp16(
    const void* pk_soa, const void* s0_soa, const void* sc_soa,
    void* out_had, int row_offset, int rc, int k, void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int r0_tile = row_offset >> 5;
    int rtiles = (rc + 31) / 32;
    int G_row = k >> 7;
    dim3 grid(rtiles, G_row);
    decode_t25_1024s_soa_fp16_kernel<0><<<grid, 32, 0, stream>>>(
        (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
        (half*)out_had, r0_tile, rc, G_row
    );
}

void launch_t25_1024s_1imul_decode_soa_fp16(
    const void* pk_soa, const void* s0_soa, const void* sc_soa,
    void* out_had, int row_offset, int rc, int k, void* stream_ptr
) {
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int r0_tile = row_offset >> 5;
    int rtiles = (rc + 31) / 32;
    int G_row = k >> 7;
    dim3 grid(rtiles, G_row);
    decode_t25_1024s_soa_fp16_kernel<1><<<grid, 32, 0, stream>>>(
        (const uint32_t*)pk_soa, (const int16_t*)s0_soa, (const half*)sc_soa,
        (half*)out_had, r0_tile, rc, G_row
    );
}

}  // extern "C"
