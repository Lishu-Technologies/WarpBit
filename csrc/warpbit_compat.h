// =============================================================================
// WarpBit v0.6 — Universal NVIDIA CUDA + AMD ROCm / Hygon DCU HIP Compatibility Layer
//
// Design Principles:
//   1. ZERO overhead on NVIDIA CUDA: compiles to the exact same inline PTX
//      instructions (`lop3.b32`, `fma.rn.f16x2`, `add.rn.f16x2`, `mul.rn.f16x2`,
//      `cvt.*`, `bfe.u32`, `__shfl_*_sync`).
//   2. Universal AMD Wavefront Safety: explicit width=32 sub-warp shuffles work
//      identically on BOTH 32-lane RDNA 3/4 (gfx1100/gfx1201) AND 64-lane CDNA /
//      Hygon DCU (gfx908/gfx90a/gfx942/gfx928).
//   3. Zero external dependencies: works cleanly with standalone `nvcc`, standalone
//      `hipcc -x hip -D__HIP_PLATFORM_AMD__`, and PyTorch `cpp_extension.load`.
// =============================================================================
#pragma once

#include <stdint.h>
#include <math.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__) || defined(__HIPCC__)
  #define WARPBIT_HIP 1
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
  #include <hip/hip_bfloat16.h>
#else
  #define WARPBIT_HIP 0
  #include <cuda_runtime.h>
  #include <cuda_fp16.h>
  #include <cuda_bf16.h>
#endif

// -----------------------------------------------------------------------------
// Runtime API / Stream / Error Aliases
// -----------------------------------------------------------------------------
#if WARPBIT_HIP
  using wb_stream_t = hipStream_t;
  using wb_error_t  = hipError_t;
  #define WB_SUCCESS               hipSuccess
  #define WB_GET_ERROR_STRING(e)   hipGetErrorString(e)
  #define WB_GET_DEVICE(d)         hipGetDevice(d)
  #define WB_GET_MP_COUNT(out, d)  hipDeviceGetAttribute((out), hipDeviceAttributeMultiprocessorCount, (d))
  #define WB_MEMCPY_TO_SYMBOL(sym, src, sz) hipMemcpyToSymbol(HIP_SYMBOL(sym), (src), (sz))
  #define WB_HOST_ALLOC_MAPPED(ptr, sz)     hipHostMalloc((ptr), (sz), hipHostMallocMapped)
  #define WB_HOST_GET_DEVPTR(dp, hp)        hipHostGetDevicePointer((dp), (hp), 0)
  #define WB_HOST_FREE(hp)                  hipHostFree(hp)
  // AMD LDS is fixed 64 KB/CU; carveout/max-dynamic-smem hints are safe no-ops on HIP
  #define WB_FUNC_SET_SMEM_CARVEOUT(fn, pct) ((void)0)
  #define WB_FUNC_SET_MAX_SMEM(fn, bytes)    ((void)0)
#else
  using wb_stream_t = cudaStream_t;
  using wb_error_t  = cudaError_t;
  #define WB_SUCCESS               cudaSuccess
  #define WB_GET_ERROR_STRING(e)   cudaGetErrorString(e)
  #define WB_GET_DEVICE(d)         cudaGetDevice(d)
  #define WB_GET_MP_COUNT(out, d)  cudaDeviceGetAttribute((out), cudaDevAttrMultiProcessorCount, (d))
  #define WB_MEMCPY_TO_SYMBOL(sym, src, sz) cudaMemcpyToSymbol((sym), (src), (sz))
  #define WB_HOST_ALLOC_MAPPED(ptr, sz)     cudaHostAlloc((ptr), (sz), cudaHostAllocMapped)
  #define WB_HOST_GET_DEVPTR(dp, hp)        cudaHostGetDevicePointer((dp), (hp), 0)
  #define WB_HOST_FREE(hp)                  cudaFreeHost(hp)
  #define WB_FUNC_SET_SMEM_CARVEOUT(fn, pct) cudaFuncSetAttribute((fn), cudaFuncAttributePreferredSharedMemoryCarveout, (pct))
  #define WB_FUNC_SET_MAX_SMEM(fn, bytes)    cudaFuncSetAttribute((fn), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(bytes))
#endif

// -----------------------------------------------------------------------------
// Warp / Sub-Warp Shuffle Primitives (32-lane safe on RDNA 3/4 & CDNA/DCU!)
// -----------------------------------------------------------------------------
#if WARPBIT_HIP
  #define WB_SHFL_DOWN_32(val, delta)          __shfl_down((val), (delta), 32)
  #define WB_SHFL_DOWN_W(val, delta, width)    __shfl_down((val), (delta), (width))
  #define WB_SHFL_UP_32(val, delta)            __shfl_up((val), (delta), 32)
  #define WB_SHFL_XOR_32(val, mask)            __shfl_xor((val), (mask), 32)
  #define WB_LDG(ptr)                          (*(ptr))
#else
  #define WB_SHFL_DOWN_32(val, delta)          __shfl_down_sync(0xffffffffu, (val), (delta))
  #define WB_SHFL_DOWN_W(val, delta, width)    __shfl_down_sync(0xffffffffu, (val), (delta), (width))
  #define WB_SHFL_UP_32(val, delta)            __shfl_up_sync(0xffffffffu, (val), (delta))
  #define WB_SHFL_XOR_32(val, mask)            __shfl_xor_sync(0xffffffffu, (val), (mask))
  #define WB_LDG(ptr)                          __ldg(ptr)
#endif

// -----------------------------------------------------------------------------
// BF16 Portable Types & Conversions (NVIDIA sm_80+ HW <-> sm_70/75 & AMD HIP SW)
// -----------------------------------------------------------------------------
#if WARPBIT_HIP || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
  struct __align__(4) wb_bf16x2 {
      unsigned short lo;
      unsigned short hi;
  };
  using wb_bf16  = unsigned short;
  using wb_bf162 = wb_bf16x2;

  __device__ __forceinline__ float wb_bf16_u16_to_f32(unsigned short bits) {
      unsigned int u = ((unsigned int)bits) << 16;
      return __uint_as_float(u);
  }
  __device__ __forceinline__ unsigned short wb_f32_to_bf16_u16(float f) {
      unsigned int u = __float_as_uint(f);
      // IEEE round-to-nearest-even to BF16
      unsigned int lsb = (u >> 16) & 1u;
      unsigned int rounding_bias = 0x7FFFu + lsb;
      return (unsigned short)((u + rounding_bias) >> 16);
  }
  __device__ __forceinline__ float2 wb_bf162_to_f32x2(wb_bf162 v) {
      return make_float2(wb_bf16_u16_to_f32(v.lo), wb_bf16_u16_to_f32(v.hi));
  }
  __device__ __forceinline__ wb_bf162 wb_f32x2_to_bf162(float a, float b) {
      wb_bf162 out;
      out.lo = wb_f32_to_bf16_u16(a);
      out.hi = wb_f32_to_bf16_u16(b);
      return out;
  }
#else
  using wb_bf16  = __nv_bfloat16;
  using wb_bf162 = __nv_bfloat162;

  __device__ __forceinline__ float wb_bf16_u16_to_f32(unsigned short bits) {
      unsigned int u = ((unsigned int)bits) << 16;
      return __uint_as_float(u);
  }
  __device__ __forceinline__ unsigned short wb_f32_to_bf16_u16(float f) {
      __nv_bfloat16 b = __float2bfloat16_rn(f);
      return *reinterpret_cast<const unsigned short*>(&b);
  }
  __device__ __forceinline__ float2 wb_bf162_to_f32x2(wb_bf162 v) {
      return __bfloat1622float2(v);
  }
  __device__ __forceinline__ wb_bf162 wb_f32x2_to_bf162(float a, float b) {
      return __floats2bfloat162_rn(a, b);
  }
#endif

// -----------------------------------------------------------------------------
// Register-Level FP16 / FP16x2 / Bitwise Helpers (Zero-overhead PTX on CUDA)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float wb_f16_to_f32(unsigned short v) {
#if WARPBIT_HIP
    __half h = *reinterpret_cast<const __half*>(&v);
    return __half2float(h);
#else
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(v));
    return x;
#endif
}

__device__ __forceinline__ unsigned short wb_f32_to_f16(float v) {
#if WARPBIT_HIP
    __half h = __float2half_rn(v);
    return *reinterpret_cast<const unsigned short*>(&h);
#else
    unsigned short x;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(x) : "f"(v));
    return x;
#endif
}

__device__ __forceinline__ unsigned int wb_f32x2_to_f16x2(float lo, float hi) {
#if WARPBIT_HIP
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned int*>(&h2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int h;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h) : "f"(lo), "f"(hi));
    return h;
#else
    return (unsigned int)wb_f32_to_f16(lo) | ((unsigned int)wb_f32_to_f16(hi) << 16);
#endif
}

// lop3.b32 truth table 0xEA = (a & b) | c
__device__ __forceinline__ unsigned int wb_lop3_ea(unsigned int a, unsigned int b, unsigned int c) {
#if WARPBIT_HIP
    return (a & b) | c;
#else
    unsigned int r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

__device__ __forceinline__ unsigned int wb_f16x2_add(unsigned int a, unsigned int b) {
#if WARPBIT_HIP
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hr = __hadd2(ha, hb);
    return *reinterpret_cast<const unsigned int*>(&hr);
#else
    unsigned int r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#endif
}

__device__ __forceinline__ unsigned int wb_f16x2_mul(unsigned int a, unsigned int b) {
#if WARPBIT_HIP
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hr = __hmul2(ha, hb);
    return *reinterpret_cast<const unsigned int*>(&hr);
#else
    unsigned int r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#endif
}

__device__ __forceinline__ unsigned int wb_f16x2_fma(unsigned int a, unsigned int b, unsigned int c) {
#if WARPBIT_HIP
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hb = *reinterpret_cast<const __half2*>(&b);
    __half2 hc = *reinterpret_cast<const __half2*>(&c);
    __half2 hr = __hfma2(ha, hb, hc);
    return *reinterpret_cast<const unsigned int*>(&hr);
#else
    unsigned int r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#endif
}

__device__ __forceinline__ unsigned int wb_bfe5(unsigned int v, unsigned int pos) {
#if WARPBIT_HIP
    return (v >> pos) & 31u;
#else
    unsigned int r;
    asm("bfe.u32 %0, %1, %2, 5;" : "=r"(r) : "r"(v), "r"(pos));
    return r;
#endif
}
