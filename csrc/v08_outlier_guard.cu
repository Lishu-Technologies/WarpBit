// ==============================================================================
// WarpBit v0.8 — Zero-Data Outlier Guard Fused Salient-Column Residual Library
// Pure Standalone Single-Source NVIDIA CUDA (sm_70..sm_120) + AMD ROCm / Hygon DCU HIP
// ZERO PyTorch C++ headers, ZERO JIT compile latency, 100% CUDA/HIP Graph safe!
//
// Computes in-place with ZERO intermediate gather allocations:
//   Dense: y[b, m]     += sum_{j=0}^{K_sal-1} w_sal[m, j] * x[b, col_idx[j]]
//   3D MoE: y[k_idx,m] += sum_{j=0}^{K_sal-1} w_sal[e, m, j] * x[x_idx, col_idx[e, j]]
// ==============================================================================
#include "warpbit_compat.h"
#include <stdint.h>

typedef unsigned short u16;

template <bool IS_BF16>
__device__ __forceinline__ float v08_load_f32(const u16* ptr) {
    if constexpr (IS_BF16) {
        return wb_bf16_u16_to_f32(*ptr);
    } else {
        return wb_f16_to_f32(*ptr);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ void v08_store_u16(u16* ptr, float v) {
    if constexpr (IS_BF16) {
        *ptr = wb_f32_to_bf16_u16(v);
    } else {
        *ptr = wb_f32_to_f16(v);
    }
}

// Dense linear salient-column fused gather-GEMV residual:
//   grid = (ceil(M / 128), B), block = 128, smem = K_sal * sizeof(float)
template <bool IS_BF16>
__global__ void v08_outlier_residual_add_kernel(
    u16* __restrict__ y,                 // [B, M] in-place
    const u16* __restrict__ x,           // [B, K] (UNROTATED input!)
    const u16* __restrict__ w_sal,       // [M, K_sal]
    const int32_t* __restrict__ col_idx, // [K_sal]
    int M, int K, int K_sal
) {
    extern __shared__ float s_xsal[];
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const u16* x_b = x + (size_t)b * K;

    for (int j = tid; j < K_sal; j += blockDim.x) {
        int c = col_idx[j];
        s_xsal[j] = (c >= 0 && c < K) ? v08_load_f32<IS_BF16>(x_b + c) : 0.0f;
    }
    __syncthreads();

    const int m = blockIdx.x * blockDim.x + tid;
    if (m >= M) return;

    const u16* w_row = w_sal + (size_t)m * K_sal;
    float acc = 0.0f;
    int j = 0;
    for (; j + 3 < K_sal; j += 4) {
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 0), s_xsal[j + 0], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 1), s_xsal[j + 1], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 2), s_xsal[j + 2], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 3), s_xsal[j + 3], acc);
    }
    for (; j < K_sal; ++j) {
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j), s_xsal[j], acc);
    }

    u16* y_ptr = y + (size_t)b * M + m;
    float y_cur = v08_load_f32<IS_BF16>(y_ptr);
    v08_store_u16<IS_BF16>(y_ptr, y_cur + acc);
}

// 1-Launch 3D MoE salient-column fused gather-GEMV residual:
//   y[k_idx, m] += sum_{j=0}^{K_sal-1} w_sal[e_id, m, j] * x[x_idx, col_idx[e_id, j]]
//   grid = (ceil(M / 128), K_tot), block = 128, smem = K_sal * sizeof(float)
template <bool IS_BF16>
__global__ void v08_moe_outlier_residual_add_kernel(
    u16* __restrict__ y,                 // [K_tot, M] in-place
    const u16* __restrict__ x,           // [B_x, K] (UNROTATED input!)
    const u16* __restrict__ w_sal,       // [E, M, K_sal]
    const int32_t* __restrict__ col_idx, // [E, K_sal]
    const int64_t* __restrict__ topk_ids,// [K_tot]
    int M, int K, int K_sal, int x_stride_div
) {
    extern __shared__ float s_xsal[];
    const int k_idx = blockIdx.y;
    const int e_id = (int)topk_ids[k_idx];
    const int x_idx = (x_stride_div <= 0) ? 0 : (k_idx / x_stride_div);
    const int tid = threadIdx.x;

    const u16* x_b = x + (size_t)x_idx * K;
    const int32_t* c_e = col_idx + (size_t)e_id * K_sal;
    for (int j = tid; j < K_sal; j += blockDim.x) {
        int c = c_e[j];
        s_xsal[j] = (c >= 0 && c < K) ? v08_load_f32<IS_BF16>(x_b + c) : 0.0f;
    }
    __syncthreads();

    const int m = blockIdx.x * blockDim.x + tid;
    if (m >= M) return;

    const u16* w_row = w_sal + ((size_t)e_id * M + (size_t)m) * K_sal;
    float acc = 0.0f;
    int j = 0;
    for (; j + 3 < K_sal; j += 4) {
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 0), s_xsal[j + 0], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 1), s_xsal[j + 1], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 2), s_xsal[j + 2], acc);
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j + 3), s_xsal[j + 3], acc);
    }
    for (; j < K_sal; ++j) {
        acc = fmaf(v08_load_f32<IS_BF16>(w_row + j), s_xsal[j], acc);
    }

    u16* y_ptr = y + (size_t)k_idx * M + m;
    float y_cur = v08_load_f32<IS_BF16>(y_ptr);
    v08_store_u16<IS_BF16>(y_ptr, y_cur + acc);
}

// Zero salient columns in-place on [B, K] u16 tensor (exact 0.0 in BOTH FP16 and BF16!).
// Called after copying x -> x_masked BEFORE F2-Chirp rotation to guarantee 0.0% outlier leakage!
__global__ void v08_zero_cols_u16_kernel(
    u16* __restrict__ x_dst,
    const int32_t* __restrict__ col_idx,
    int K, int K_sal
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K_sal) return;
    const int b = blockIdx.y;
    const int c = col_idx[j];
    if (c >= 0 && c < K) {
        x_dst[(size_t)b * K + c] = 0u;
    }
}

extern "C" {

void launch_v08_copy_and_mask_u16(
    u16* x_dst, const u16* x_src, const int32_t* col_idx,
    int B, int K, int K_sal, void* stream_ptr
) {
    if (B <= 0 || K <= 0) return;
    wb_stream_t st = (wb_stream_t)stream_ptr;
#if WARPBIT_HIP
    hipMemcpyAsync(x_dst, x_src, (size_t)B * (size_t)K * sizeof(u16), hipMemcpyDeviceToDevice, st);
#else
    cudaMemcpyAsync(x_dst, x_src, (size_t)B * (size_t)K * sizeof(u16), cudaMemcpyDeviceToDevice, st);
#endif
    if (K_sal > 0) {
        dim3 grid((K_sal + 63) / 64, B);
        v08_zero_cols_u16_kernel<<<grid, 64, 0, st>>>(x_dst, col_idx, K, K_sal);
    }
}

void launch_v08_outlier_residual_fp16(
    u16* y, const u16* x, const u16* w_sal, const int32_t* col_idx,
    int B, int M, int K, int K_sal, void* stream_ptr
) {
    if (B <= 0 || M <= 0 || K_sal <= 0) return;
    dim3 grid((M + 127) / 128, B);
    size_t smem = (size_t)K_sal * sizeof(float);
    v08_outlier_residual_add_kernel<false><<<grid, 128, smem, (wb_stream_t)stream_ptr>>>(
        y, x, w_sal, col_idx, M, K, K_sal
    );
}

void launch_v08_outlier_residual_bf16(
    u16* y, const u16* x, const u16* w_sal, const int32_t* col_idx,
    int B, int M, int K, int K_sal, void* stream_ptr
) {
    if (B <= 0 || M <= 0 || K_sal <= 0) return;
    dim3 grid((M + 127) / 128, B);
    size_t smem = (size_t)K_sal * sizeof(float);
    v08_outlier_residual_add_kernel<true><<<grid, 128, smem, (wb_stream_t)stream_ptr>>>(
        y, x, w_sal, col_idx, M, K, K_sal
    );
}

void launch_v08_moe_outlier_residual_fp16(
    u16* y, const u16* x, const u16* w_sal, const int32_t* col_idx, const int64_t* topk_ids,
    int K_tot, int M, int K, int K_sal, int x_stride_div, void* stream_ptr
) {
    if (K_tot <= 0 || M <= 0 || K_sal <= 0) return;
    dim3 grid((M + 127) / 128, K_tot);
    size_t smem = (size_t)K_sal * sizeof(float);
    v08_moe_outlier_residual_add_kernel<false><<<grid, 128, smem, (wb_stream_t)stream_ptr>>>(
        y, x, w_sal, col_idx, topk_ids, M, K, K_sal, x_stride_div
    );
}

void launch_v08_moe_outlier_residual_bf16(
    u16* y, const u16* x, const u16* w_sal, const int32_t* col_idx, const int64_t* topk_ids,
    int K_tot, int M, int K, int K_sal, int x_stride_div, void* stream_ptr
) {
    if (K_tot <= 0 || M <= 0 || K_sal <= 0) return;
    dim3 grid((M + 127) / 128, K_tot);
    size_t smem = (size_t)K_sal * sizeof(float);
    v08_moe_outlier_residual_add_kernel<true><<<grid, 128, smem, (wb_stream_t)stream_ptr>>>(
        y, x, w_sal, col_idx, topk_ids, M, K, K_sal, x_stride_div
    );
}

}
