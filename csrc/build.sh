#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${WARPBIT_LIB_DIR:-$SCRIPT_DIR/../warpbit/lib}"
mkdir -p "$OUT_DIR"

# Auto-detect GPU compute capability unless CUDA_ARCH is explicitly specified
if [ -n "${CUDA_ARCH:-}" ]; then
  ARCH="$CUDA_ARCH"
else
  ARCH="$(python3 -c 'import torch; cc=torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (8,6); print(f"sm_{cc[0]}{cc[1]}")' 2>/dev/null || echo sm_86)"
fi

NVCC_BIN="${NVCC:-$(command -v nvcc || true)}"
if [ -z "$NVCC_BIN" ]; then
  NVCC_BIN="$(python3 -c 'import pathlib, site; p=[x for d in site.getsitepackages() for x in pathlib.Path(d).glob("nvidia/cu*/bin/nvcc")]; print(p[0] if p else "")' 2>/dev/null || true)"
fi
if [ -z "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found. Install CUDA toolkit or set NVCC=/path/to/nvcc" >&2
  exit 1
fi

echo "[WarpBit build] arch=${ARCH} | nvcc=${NVCC_BIN} | out=${OUT_DIR}"

echo "  (1/4) Compiling h4_kernels.cu -> libwarpbit_h4.so"
"$NVCC_BIN" -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/h4_kernels.cu" -o "$OUT_DIR/libwarpbit_h4.so"

echo "  (2/4) Compiling t25_trellis_kernels.cu -> libwarpbit_t25.so"
"$NVCC_BIN" -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/t25_trellis_kernels.cu" -o "$OUT_DIR/libwarpbit_t25.so"

echo "  (3/4) Compiling t25_1024s_kernels.cu -> libwarpbit_t25_1024s.so"
"$NVCC_BIN" -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/t25_1024s_kernels.cu" -o "$OUT_DIR/libwarpbit_t25_1024s.so"

echo "  (4/5) Compiling zc_embed.cu -> libwarpbit_zc.so"
"$NVCC_BIN" -O3 -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/zc_embed.cu" -o "$OUT_DIR/libwarpbit_zc.so"

echo "  (5/6) Compiling f2_256s_dualpipe.cu -> libwarpbit_256s.so"
"$NVCC_BIN" -O3 -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/f2_256s_dualpipe.cu" -o "$OUT_DIR/libwarpbit_256s.so"

echo "  (6/6) Compiling warpinf_f2_kv.cu -> libwarpbit_infkv.so"
"$NVCC_BIN" -O3 --use_fast_math -arch="$ARCH" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/warpinf_f2_kv.cu" -o "$OUT_DIR/libwarpbit_infkv.so"

ls -lh "$OUT_DIR"/libwarpbit_*.so
echo "[WarpBit build] SUCCESS"
