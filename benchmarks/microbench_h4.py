import os
from pathlib import Path
import ctypes, time, math
import torch

lib = ctypes.CDLL(os.environ.get("N64_H4_LIB", str(Path(__file__).resolve().parent / "libwarpbit_h4.so")))
lib.launch_h4_fwht128_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.launch_h4_pack_tiled.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.launch_h4_project_fp16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]
lib.launch_h4_decode_from_tiled_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

stream = torch.cuda.current_stream().cuda_stream

# 1. Verify FWHT-128 orthogonality (H * H = I) & speed!
x_test = torch.randn((8, 4096), device="cuda", dtype=torch.float16)
x_h = torch.empty_like(x_test)
x_hh = torch.empty_like(x_test)
lib.launch_h4_fwht128_fp16(x_test.data_ptr(), x_h.data_ptr(), 8, 4096, stream)
lib.launch_h4_fwht128_fp16(x_h.data_ptr(), x_hh.data_ptr(), 8, 4096, stream)
torch.cuda.synchronize()
fwht_err = (x_hh - x_test).abs().max().item()
for _ in range(20):
    lib.launch_h4_fwht128_fp16(x_test.data_ptr(), x_h.data_ptr(), 8, 4096, stream)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(200):
    lib.launch_h4_fwht128_fp16(x_test.data_ptr(), x_h.data_ptr(), 8, 4096, stream)
torch.cuda.synchronize()
fwht_us = (time.perf_counter() - t0) * 1e6 / 200
print(f"FWHT-128 CHECK: ||H(H(x)) - x||_inf = {fwht_err:.5f} | B=8 K=4096 latency = {fwht_us:.2f} us!", flush=True)
assert fwht_err < 0.02

# 2. Micro-benchmark H4-G128 zero-LUT register INT4 kernel across ALL Qwen3.5-9B shapes!
tmp_buf = torch.empty((8 * 8 * 248320,), device="cuda", dtype=torch.float32)
total_linear_us = 0.0
for label, rows, k, count in [
    ("gate_up [24576,4096]", 24576, 4096, 32),
    ("down_proj [4096,12288]", 4096, 12288, 32),
    ("in_qkvz [12288,4096]", 12288, 4096, 24),
    ("out_proj [4096,4096]", 4096, 4096, 32),
    ("qkv_proj [10240,4096]", 10240, 4096, 8),
    ("lm_head [248320,4096]", 248320, 4096, 1),
]:
    q_i8 = torch.randint(-8, 8, (rows, k), device="cuda", dtype=torch.int8)
    s_fp16 = (torch.rand((rows, k // 128), device="cuda", dtype=torch.float16) * 0.05 + 0.01).contiguous()
    qt = torch.empty((rows // 16, k // 128, 2, 32, 4), device="cuda", dtype=torch.int32)
    lib.launch_h4_pack_tiled(q_i8.data_ptr(), qt.data_ptr(), rows, k, stream)
    w_dec = torch.empty((rows, k), device="cuda", dtype=torch.float16)
    lib.launch_h4_decode_from_tiled_fp16(qt.data_ptr(), s_fp16.data_ptr(), w_dec.data_ptr(), rows, k, stream)
    torch.cuda.synchronize()
    w_ref = (q_i8.to(torch.float16).view(rows, k // 128, 128) * s_fp16.unsqueeze(-1)).view(rows, k)
    dec_err = (w_dec - w_ref).abs().max().item()
    assert dec_err == 0.0, f"Decode mismatch: {dec_err}"

    x = torch.randn((8, k), device="cuda", dtype=torch.float16)
    y = torch.empty((8, rows), device="cuda", dtype=torch.float16)
    ref_y = x @ w_ref.t()
    del w_dec, w_ref, q_i8

    best = (1e9, 1, 4, 1, 0.0)
    for split in (1, 2, 4, 8):
        for warps in (2, 4, 8):
            for rt in (1, 2):
                if rows < 16 * warps * rt:
                    continue
                lib.launch_h4_project_fp16(qt.data_ptr(), s_fp16.data_ptr(), x.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(), rows, k, 8, split, warps, rt, stream)
                torch.cuda.synchronize()
                rel_err = ((y - ref_y).float().norm() / (ref_y.float().norm() + 1e-8)).item()
                for _ in range(10):
                    lib.launch_h4_project_fp16(qt.data_ptr(), s_fp16.data_ptr(), x.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(), rows, k, 8, split, warps, rt, stream)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 50 if rows < 50000 else 15
                for _ in range(iters):
                    lib.launch_h4_project_fp16(qt.data_ptr(), s_fp16.data_ptr(), x.data_ptr(), y.data_ptr(), tmp_buf.data_ptr(), rows, k, 8, split, warps, rt, stream)
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) * 1e6 / iters
                if us < best[0]:
                    best = (us, split, warps, rt, rel_err)
    bw = (rows * k // 2 + rows * (k // 128) * 2) / (best[0] * 1e-6) / 1e9
    total_linear_us += best[0] * count
    print(f"  {label:24s} B=8 BEST: {best[0]:7.1f} us (split={best[1]} warps={best[2]} rt={best[3]} | eff_BW={bw:5.1f} GB/s | err={best[4]:.2e})", flush=True)

print(f"\n==> FULL 9B MODEL LINEAR TIME (B=8): {total_linear_us/1000:.2f} ms/step (vs P64L 31.2 ms/step!)", flush=True)
