#include "warpbit_compat.h"
#include <stdint.h>
#include <string.h>
#include <stdio.h>

__global__ void zc_embed_fp16_kernel(
    const uint4* __restrict__ host_emb_devptr,
    const int64_t* __restrict__ ids,
    uint4* __restrict__ out_u4,
    int n_tok, int u4_per_row, int vocab_size
) {
    const int tok = blockIdx.x;
    if (tok >= n_tok) return;
    int64_t r = ids[tok];
    if (r < 0 || r >= vocab_size) r = 0;
    const uint4* src = host_emb_devptr + (size_t)r * u4_per_row;
    uint4* dst = out_u4 + (size_t)tok * u4_per_row;
    for (int i = threadIdx.x; i < u4_per_row; i += blockDim.x) dst[i] = src[i];
}

extern "C" {

namespace {
struct ZcAllocEntry {
    void* dev_ptr;
    void* host_ptr;
};
constexpr int ZC_MAX_ALLOCS = 128;
static ZcAllocEntry g_zc_allocs[ZC_MAX_ALLOCS] = {};
} // namespace

void* zc_alloc_and_copy_mapped(const void* src_host, size_t n_bytes) {
    void* pinned_host = nullptr;
    wb_error_t e1 = WB_HOST_ALLOC_MAPPED(&pinned_host, n_bytes);
    if (e1 != WB_SUCCESS) {
        fprintf(stderr, "[zc_embed] host mapped alloc failed: %s\n", WB_GET_ERROR_STRING(e1));
        return nullptr;
    }
    memcpy(pinned_host, src_host, n_bytes);
    void* dev_ptr = nullptr;
    wb_error_t e2 = WB_HOST_GET_DEVPTR(&dev_ptr, pinned_host);
    if (e2 != WB_SUCCESS) {
        fprintf(stderr, "[zc_embed] host get devptr failed: %s\n", WB_GET_ERROR_STRING(e2));
        WB_HOST_FREE(pinned_host);
        return nullptr;
    }
    for (int i = 0; i < ZC_MAX_ALLOCS; ++i) {
        if (g_zc_allocs[i].dev_ptr == nullptr) {
            g_zc_allocs[i].dev_ptr = dev_ptr;
            g_zc_allocs[i].host_ptr = pinned_host;
            break;
        }
    }
    return dev_ptr;
}

int zc_free_mapped(void* dev_ptr) {
    if (dev_ptr == nullptr) return 0;
    for (int i = 0; i < ZC_MAX_ALLOCS; ++i) {
        if (g_zc_allocs[i].dev_ptr == dev_ptr) {
            void* hp = g_zc_allocs[i].host_ptr;
            g_zc_allocs[i].dev_ptr = nullptr;
            g_zc_allocs[i].host_ptr = nullptr;
            wb_error_t e = WB_HOST_FREE(hp);
            return (e == WB_SUCCESS) ? 0 : -1;
        }
    }
    // Fallback if allocated directly with unified addressing
    wb_error_t e = WB_HOST_FREE(dev_ptr);
    return (e == WB_SUCCESS) ? 0 : -1;
}

void launch_zc_embed_fp16(
    const void* host_emb_devptr, const int64_t* ids, void* out_fp16,
    int n_tok, int k, int vocab_size, void* stream_ptr
) {
    if (n_tok <= 0) return;
    zc_embed_fp16_kernel<<<n_tok, 256, 0, (wb_stream_t)stream_ptr>>>(
        reinterpret_cast<const uint4*>(host_emb_devptr), ids,
        reinterpret_cast<uint4*>(out_fp16), n_tok, k >> 3, vocab_size
    );
}

}
