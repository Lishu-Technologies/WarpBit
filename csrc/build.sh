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
if [ -z "$NVCC_BIN" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
  NVCC_BIN="/usr/local/cuda/bin/nvcc"
fi
if [ -z "$NVCC_BIN" ]; then
  NVCC_BIN="$(python3 -c 'import pathlib, site; p=[x for d in site.getsitepackages() for x in pathlib.Path(d).glob("nvidia/cu*/bin/nvcc")]; print(p[0] if p else "")' 2>/dev/null || true)"
fi
if [ -z "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found. Install CUDA toolkit or set NVCC=/path/to/nvcc" >&2
  exit 1
fi

# Build forward-compatible SASS+PTX gencode flags for RTX 30 (sm_86), 40 (sm_89), H100 (sm_90), 50 (sm_120)
CC_NUM="${ARCH#sm_}"
NVCC_VER="$("$NVCC_BIN" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p' | head -n1 || echo "12.0")"
NVCC_MAJ="${NVCC_VER%%.*}"
NVCC_MIN="${NVCC_VER#*.}"
NVCC_NUM=$(( ${NVCC_MAJ:-12} * 100 + ${NVCC_MIN:-0} ))

if [ "${CC_NUM:-86}" -ge 120 ] && [ "$NVCC_NUM" -lt 1208 ]; then
  echo "[WarpBit build] Detected Blackwell (${ARCH}) with nvcc ${NVCC_VER} (<12.8) -> emitting compute_90 PTX for hardware JIT!"
  GENCODE_FLAGS=("-gencode=arch=compute_90,code=compute_90")
elif [ "${CC_NUM:-86}" -ge 90 ] && [ "$NVCC_NUM" -lt 1200 ]; then
  GENCODE_FLAGS=("-gencode=arch=compute_86,code=compute_86")
else
  GENCODE_FLAGS=("-gencode=arch=compute_${CC_NUM},code=sm_${CC_NUM}" "-gencode=arch=compute_${CC_NUM},code=compute_${CC_NUM}")
fi

echo "[WarpBit build] arch=${ARCH} | nvcc=${NVCC_BIN} (${NVCC_VER}) | flags=${GENCODE_FLAGS[*]} | out=${OUT_DIR}"

echo "  (1/9) Compiling h4_kernels.cu -> libwarpbit_h4.so"
"$NVCC_BIN" -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/h4_kernels.cu" -o "$OUT_DIR/libwarpbit_h4.so"

echo "  (2/9) Compiling t25_trellis_kernels.cu -> libwarpbit_t25.so"
"$NVCC_BIN" -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/t25_trellis_kernels.cu" -o "$OUT_DIR/libwarpbit_t25.so"

echo "  (3/9) Compiling t25_1024s_kernels.cu -> libwarpbit_t25_1024s.so"
"$NVCC_BIN" -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/t25_1024s_kernels.cu" -o "$OUT_DIR/libwarpbit_t25_1024s.so"

echo "  (4/9) Compiling zc_embed.cu -> libwarpbit_zc.so"
"$NVCC_BIN" -O3 "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/zc_embed.cu" -o "$OUT_DIR/libwarpbit_zc.so"

echo "  (5/9) Compiling f2_256s_dualpipe.cu -> libwarpbit_256s.so"
"$NVCC_BIN" -O3 "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/f2_256s_dualpipe.cu" -o "$OUT_DIR/libwarpbit_256s.so"

echo "  (6/9) Compiling warpinf_f2_kv.cu -> libwarpbit_infkv.so"
"$NVCC_BIN" -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/warpinf_f2_kv.cu" -o "$OUT_DIR/libwarpbit_infkv.so"

echo "  (7/9) Compiling warpbit_universal_ep.cu -> libwarpbit_ep.so"
"$NVCC_BIN" -std=c++17 -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/warpbit_universal_ep.cu" -o "$OUT_DIR/libwarpbit_ep.so"

echo "  (8/9) Compiling v08_outlier_guard.cu -> libwarpbit_v08.so"
"$NVCC_BIN" -O3 --use_fast_math "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/v08_outlier_guard.cu" -o "$OUT_DIR/libwarpbit_v08.so"

echo "  (9/9) Compiling nemotron_fast_kernels.cu -> libwarpbit_nemotron.so"
"$NVCC_BIN" -O3 "${GENCODE_FLAGS[@]}" -Xcompiler -fPIC -shared \
  "$SCRIPT_DIR/nemotron_fast_kernels.cu" -o "$OUT_DIR/libwarpbit_nemotron.so"

ls -lh "$OUT_DIR"/libwarpbit_*.so
echo "[WarpBit build] SUCCESS"
