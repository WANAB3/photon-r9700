#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RADIANCE_DIR="${RADIANCE_DIR:?Set RADIANCE_DIR to your Radiance 2.5 - 2.9+ source tree}"
CXX="${CXX:-c++}"
ABI_INC="$RADIANCE_DIR/abi"
OUT_DIR="$NATIVE_DIR/dist/kernels"
BUILD_DIR="$SCRIPT_DIR/build"

mkdir -p "$OUT_DIR" "$BUILD_DIR"

if [ "${1:-}" = "--cpu-only" ]; then
  echo "[CPU 1/2] Compiling photon_r4d_ref.cpp (host-only) ..."
  "$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
    -I"$ABI_INC" -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/photon_r4d_ref.cpp" -o "$BUILD_DIR/photon_r4d_ref_host.o"

  echo "[CPU 2/2] Compiling & linking test_photon_r4d_host ..."
  "$CXX" -std=c++20 -O3 -ffp-contract=off \
    -I"$ABI_INC" -I"$SCRIPT_DIR" \
    "$SCRIPT_DIR/test_photon_r4d_host.cpp" \
    "$BUILD_DIR/photon_r4d_ref_host.o" \
    -o "$BUILD_DIR/test_photon_r4d_host"
  echo "Built: $BUILD_DIR/test_photon_r4d_host"
  exit 0
fi

ROCM_DIR="${ROCM_DIR:?Set ROCM_DIR to your ROCm SDK root (containing bin/hipcc)}"
GPU_ARCH="${GPU_ARCH:-gfx1201}"
HIPCC="$ROCM_DIR/bin/hipcc"

echo "[1/6] Compiling photon_r4d_ref.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_ref.cpp" -o "$BUILD_DIR/photon_r4d_ref.o"

echo "[2/6] Compiling photon_r4d_exports.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_exports.cpp" -o "$BUILD_DIR/photon_r4d_exports.o"

echo "[3/6] Compiling photon_r4d_kernels.hip ($GPU_ARCH) ..."
"$HIPCC" --offload-arch="$GPU_ARCH" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_kernels.hip" -o "$BUILD_DIR/photon_r4d_kernels.o"

echo "[4/6] Compiling test_photon_r4d.cpp & test_photon_r4d_host.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -D__HIP_PLATFORM_AMD__ \
  -I"$ABI_INC" -I"$SCRIPT_DIR" -I"$ROCM_DIR/include" \
  -c "$SCRIPT_DIR/test_photon_r4d.cpp" -o "$BUILD_DIR/test_photon_r4d.o"

"$CXX" -std=c++20 -O3 -ffp-contract=off \
  -I"$ABI_INC" -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/test_photon_r4d_host.cpp" \
  "$BUILD_DIR/photon_r4d_ref.o" \
  -o "$BUILD_DIR/test_photon_r4d_host"

echo "[5/6] Linking dist/kernels/photon_r4d.so ..."
"$HIPCC" --offload-arch="$GPU_ARCH" -shared -fPIC \
  "$BUILD_DIR/photon_r4d_ref.o" \
  "$BUILD_DIR/photon_r4d_exports.o" \
  "$BUILD_DIR/photon_r4d_kernels.o" \
  -Wl,-rpath,"$ROCM_DIR/lib" \
  -o "$OUT_DIR/photon_r4d.so"

echo "[6/6] Linking test_photon_r4d ..."
"$HIPCC" --offload-arch="$GPU_ARCH" \
  "$BUILD_DIR/test_photon_r4d.o" \
  "$BUILD_DIR/photon_r4d_ref.o" \
  "$BUILD_DIR/photon_r4d_kernels.o" \
  -Wl,-rpath,"$ROCM_DIR/lib" \
  -o "$BUILD_DIR/test_photon_r4d"

echo "Built: $OUT_DIR/photon_r4d.so"
echo "Built: $BUILD_DIR/test_photon_r4d"
echo "Built: $BUILD_DIR/test_photon_r4d_host"
