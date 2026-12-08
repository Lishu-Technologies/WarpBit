"""Standalone microbenchmark & correctness check for Native64 Route B 2.5-bit Dual-Pipe B=1 CUDA kernel."""
import ctypes
from pathlib import Path
import torch

CSRC = Path(__file__).resolve().parent
lib = ctypes.CDLL(str(CSRC / "libwarpbit_t25.so"))
lib.t2p5_init_b1.argtypes = []
lib.t2p5_init_b1()
lib.launch_t2p5_pack_tiled.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
lib.launch_t2p5_project_fp16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
lib.launch_t2p5_decode_rows_fp16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]

SHAPES = [
    ("gate_up [34816, 5120]", 34816, 5120, 64),
    ("down    [5120, 17408]",  5120, 17408, 64),
    ("qkvz    [16384, 5120]", 16384, 5120, 48),
    ("out_gdn [5120, 6144] ",  5120, 6144, 48),
    ("ba      [128, 5120]  ",   128, 5120, 48),
    ("qkv_att [14336, 5120]", 14336, 5120, 16),
    ("o_att   [5120, 6144] ",  5120, 6144, 16),
]

def bench(fn, iters=60, warmup=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

def main():
    tmp = torch.empty((8 * 34816,), device="cuda", dtype=torch.float32)
    st = torch.cuda.current_stream().cuda_stream
    tot_ms = 0.0
    tot_bytes = 0

    for name, rows, k, count in SHAPES:
        torch.manual_seed(0)
        bits = torch.randint(0, 32, (rows, k // 2), device="cuda", dtype=torch.uint8)
        nblk = (rows >> 4) * (k >> 8) * 2 * 32
        qu4 = torch.empty((nblk, 4), device="cuda", dtype=torch.int32)
        qu1 = torch.empty((nblk,), device="cuda", dtype=torch.int32)
        sf  = (torch.randn((rows, k // 128), device="cuda", dtype=torch.float16) * 0.02).contiguous()
        lib.launch_t2p5_pack_tiled(bits.data_ptr(), qu4.data_ptr(), qu1.data_ptr(), rows, k, st)

        x = torch.randn((1, k), device="cuda", dtype=torch.float16) * 0.5
        y = torch.empty((1, rows), device="cuda", dtype=torch.float16)
        w_ref = torch.empty((rows, k), device="cuda", dtype=torch.float16)
        lib.launch_t2p5_decode_rows_fp16(qu4.data_ptr(), qu1.data_ptr(), sf.data_ptr(), w_ref.data_ptr(), 0, rows, k, st)
        y_ref = torch.matmul(x.float(), w_ref.float().T)

        lib.launch_t2p5_project_fp16(qu4.data_ptr(), qu1.data_ptr(), sf.data_ptr(), x.data_ptr(), y.data_ptr(), tmp.data_ptr(), rows, k, 1, 1, 8, st)
        torch.cuda.synchronize()
        rel_err = ((y.float() - y_ref).norm() / (y_ref.norm() + 1e-8)).item()

        ms = bench(lambda: lib.launch_t2p5_project_fp16(
            qu4.data_ptr(), qu1.data_ptr(), sf.data_ptr(), x.data_ptr(), y.data_ptr(), tmp.data_ptr(), rows, k, 1, 1, 8, st
        ))
        nbytes = qu4.nbytes + qu1.nbytes + sf.nbytes
        bw = nbytes / (ms * 1e6)
        tot_ms += ms * count
        tot_bytes += nbytes * count
        print(f"{name} | {ms*1e3:6.1f} us | {bw:6.1f} GB/s | rel_err={rel_err:.6f}")
        del bits, qu4, qu1, sf, w_ref

    print(f"\n=== 64-Layer Qwen3.5-27B Linear Total ({tot_bytes/1e9:.2f} GB): {tot_ms:.2f} ms/step ({tot_bytes/(tot_ms*1e6):.1f} GB/s) ===")

if __name__ == "__main__":
    main()
