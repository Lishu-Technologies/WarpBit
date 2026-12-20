#!/usr/bin/env bash
set -euo pipefail

# Universal AMD ROCm / Hygon DCU HIP Kernel Builder for WarpBit v0.9
# Supports:
#   - Consumer AMD RDNA 3 (RX 7900 XTX / 7800 XT / W7900D: gfx1100 / gfx1101)
#   - Consumer AMD RDNA 4 (RX 9070 XT / 9060 XT: gfx1201 / gfx1200)
#   - Data-Center AMD CDNA (MI250X / MI300X / MI325X: gfx90a / gfx942)
#   - Hygon DCU (gfx928 / gfx926)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/../warpbit/lib"
mkdir -p "${OUT_DIR}"

HIPCC="${HIPCC:-$(command -v hipcc || echo /opt/rocm/bin/hipcc)}"
if [[ ! -x "${HIPCC}" ]]; then
  echo "[WarpBit HIP build] ERROR: hipcc not found. Install ROCm toolkit or set HIPCC=/path/to/hipcc" >&2
  exit 1
fi

ARCH="${ROCM_ARCH:-${HIP_ARCH:-}}"
if [[ -z "${ARCH}" ]]; then
  ARCH="$(python3 - <<'PY' 2>/dev/null || true
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gcn = getattr(props, "gcnArchName", "") or ""
    # Strip feature suffixes like :sramecc+:xnack-
    print(gcn.split(":")[0])
PY
)"
fi
if [[ -z "${ARCH}" ]] && command -v rocminfo >/dev/null 2>&1; then
  ARCH="$(rocminfo | grep -oE 'gfx[0-9a-f]+' | head -n1 || true)"
fi
ARCH="${ARCH:-gfx1100}"

FLAGS="-O3 -x hip -D__HIP_PLATFORM_AMD__ --offload-arch=${ARCH} -fPIC -shared"
echo "[WarpBit HIP build] Compiler: ${HIPCC}"
echo "[WarpBit HIP build] Target GPU Arch: ${ARCH}"
echo "[WarpBit HIP build] Output: ${OUT_DIR}"

echo "  Compiling h4_kernels.cu -> libwarpbit_h4.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/h4_kernels.cu" -o "${OUT_DIR}/libwarpbit_h4.so"

echo "  Compiling f2_256s_dualpipe.cu -> libwarpbit_256s.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/f2_256s_dualpipe.cu" -o "${OUT_DIR}/libwarpbit_256s.so"

echo "  Compiling warpinf_f2_kv.cu -> libwarpbit_infkv.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/warpinf_f2_kv.cu" -o "${OUT_DIR}/libwarpbit_infkv.so"

echo "  Compiling zc_embed.cu -> libwarpbit_zc.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/zc_embed.cu" -o "${OUT_DIR}/libwarpbit_zc.so"

echo "  Compiling warpbit_universal_ep.cu -> libwarpbit_ep.so"
"${HIPCC}" -std=c++17 ${FLAGS} "${SCRIPT_DIR}/warpbit_universal_ep.cu" -o "${OUT_DIR}/libwarpbit_ep.so"

echo "  Compiling v08_outlier_guard.cu -> libwarpbit_v08.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/v08_outlier_guard.cu" -o "${OUT_DIR}/libwarpbit_v08.so"

echo "  Compiling nemotron_fast_kernels.cu -> libwarpbit_nemotron.so"
"${HIPCC}" ${FLAGS} "${SCRIPT_DIR}/nemotron_fast_kernels.cu" -o "${OUT_DIR}/libwarpbit_nemotron.so"

ls -lh "${OUT_DIR}"/libwarpbit_*.so
echo "[WarpBit HIP build] SUCCESS (${ARCH})"
