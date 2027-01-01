/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * WarpBit Consumer Multi-Architecture Native Runtime C-ABI Header (v1.0)
 *
 * Copyright 2025-2027 Lishu Technologies (WarpBit Team)
 *
 * This header defines the stable C ABI implemented by the prebuilt native
 * GPU runtime libraries (`libwarpbit_consumer_<arch>.so`) across:
 *   - NVIDIA CUDA: sm_75 (RTX 20), sm_86 (RTX 30), sm_89 (RTX 40 / L4), sm_120 (RTX 50)
 *   - AMD ROCm/HIP: gfx1100 (RX 7000), gfx1201 (RX 9000)
 *
 * Zero framework headers (no PyTorch/Python dependency). All runtime hot paths
 * operate strictly on caller-provided device pointers and pre-allocated context
 * scratch buffers (`hot_path_mallocs == 0`).
 */

#ifndef WARPBIT_ABI_H
#define WARPBIT_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
typedef enum wb_c_status_e {
    WB_C_OK      =  0,
    WB_C_ERR_ARG = -1,
    WB_C_ERR_MEM = -2,
    WB_C_ERR_GPU = -3,
    WB_C_ERR_WS  = -4,
    WB_C_ERR_BL  = -5,
    WB_C_ERR_DT  = -6
} wb_c_status_t;

/* Activation / output element types */
typedef enum wb_c_dtype_e {
    WB_DTYPE_FP16 = 0,
    WB_DTYPE_BF16 = 1
} wb_c_dtype_t;

/* Compressed weight format tiers */
typedef enum wb_c_tier_e {
    WB_TIER_H2   = 0,
    WB_TIER_H3   = 1,
    WB_TIER_H4   = 2,
    WB_TIER_H5   = 3,
    WB_TIER_H6   = 4,
    WB_TIER_H8   = 5,
    WB_TIER_T20  = 6,
    WB_TIER_T3B2 = 7
} wb_c_tier_t;

/* Opaque runtime execution context (owns static scratch buffers & BLAS handle) */
typedef struct wb_c_ctx_t wb_c_ctx_t;

/* Active GPU properties queried from the native runtime */
typedef struct wb_c_dev_info_t {
    int32_t is_hip;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t has_bf16;
    int32_t sm_count;
    int64_t l2_cache_bytes;
    int64_t total_vram_bytes;
    char    device_name[128];
    char    arch_name[64];
} wb_c_dev_info_t;

/* Runtime execution telemetry (verifies native execution & zero hot-path mallocs) */
typedef struct wb_c_tel_t {
    uint64_t native_launches;
    uint64_t gemv_launches;
    uint64_t gemm_launches;
    uint64_t fwht_launches;
    uint64_t fallback_launches;
    uint64_t hot_path_mallocs;
} wb_c_tel_t;

/* Per-shape roofline autotune result */
typedef struct wb_c_tune_res_t {
    int32_t tier;
    int32_t dtype;
    int32_t best_cfg_id;
    double  best_gbps;
    double  stream_gbps;
    double  pct_stream;
    double  best_ms;
    double  all_cfg_gbps[16];
} wb_c_tune_res_t;

/* Context lifecycle */
wb_c_ctx_t* wb_c_ctx_create(size_t w_scratch_bytes, size_t x_rot_bytes);
void        wb_c_ctx_destroy(wb_c_ctx_t* ctx);
int32_t     wb_c_ctx_set_stream(wb_c_ctx_t* ctx, void* stream_ptr);
int32_t     wb_c_ctx_get_device_info(wb_c_ctx_t* ctx, wb_c_dev_info_t* out);

/* Lookup table upload (called once on model load) */
int32_t wb_c_ctx_set_codebooks(wb_c_ctx_t* ctx, const float* h_cb60_f32);
int32_t wb_c_ctx_set_trellis_codebooks(
    wb_c_ctx_t*  ctx,
    const float* h_cb_t20_4096,
    const float* h_cb_t3b2_2048,
    const float* h_rlut16
);

/* Telemetry counters */
void wb_c_ctx_reset_telemetry(wb_c_ctx_t* ctx);
void wb_c_ctx_get_telemetry(wb_c_ctx_t* ctx, wb_c_tel_t* out);

/* Core native linear / transform ops (CUDA Graph & HIP Graph safe, zero hot-path malloc) */
int32_t wb_c_fwht_rot(
    wb_c_ctx_t*  ctx,
    int32_t      dtype,
    const void*  in_x,
    const float* rs_dev,
    void*        out_x,
    int32_t      n_rows,
    int32_t      C,
    int32_t      B
);

int32_t wb_c_g32_linear(
    wb_c_ctx_t* ctx,
    int32_t     dtype,
    int32_t     tier,
    int32_t     M,
    int32_t     N,
    int32_t     K,
    const void* x_in,
    const void* pay_dev,
    const void* sc_dev,
    const void* bias_in,
    void*       y_out
);

int32_t wb_c_trellis_linear(
    wb_c_ctx_t*  ctx,
    int32_t      dtype,
    int32_t      tier,
    int32_t      M,
    int32_t      N,
    int32_t      K,
    const void*  x_in,
    const float* rs_dev,
    int32_t      rot_B,
    const void*  raw_tiles_dev,
    const void*  bias_in,
    void*        y_out
);

/* Built-in hardware verification & roofline autotune */
double  wb_op_measure_stream_gbps(size_t bytes_per_buf);
int     wb_op_selftest(void);

int32_t wb_c_autotune_dequant_g32(
    wb_c_ctx_t*      ctx,
    int32_t          dtype,
    int32_t          tier,
    int32_t          N,
    int32_t          K,
    wb_c_tune_res_t* out_res
);

int32_t wb_c_autotune_gemv_g32(
    wb_c_ctx_t*      ctx,
    int32_t          dtype,
    int32_t          tier,
    int32_t          N,
    int32_t          K,
    wb_c_tune_res_t* out_res
);

int32_t wb_c_autotune_dequant_trellis(
    wb_c_ctx_t*      ctx,
    int32_t          dtype,
    int32_t          tier,
    int32_t          N,
    int32_t          K,
    wb_c_tune_res_t* out_res
);

int32_t wb_c_autotune_gemv_trellis(
    wb_c_ctx_t*      ctx,
    int32_t          dtype,
    int32_t          tier,
    int32_t          N,
    int32_t          K,
    wb_c_tune_res_t* out_res
);

#ifdef __cplusplus
}
#endif

#endif /* WARPBIT_ABI_H */
