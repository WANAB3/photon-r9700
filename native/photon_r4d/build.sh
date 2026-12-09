#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RADIANCE_DIR="${RADIANCE_DIR:?Set RADIANCE_DIR to your Radiance 2.5 source tree}"
ROCM_DIR="${ROCM_DIR:?Set ROCM_DIR to your ROCm SDK root (containing bin/hipcc)}"
GPU_ARCH="${GPU_ARCH:-gfx1201}"

HIPCC="$ROCM_DIR/bin/hipcc"
CXX="${CXX:-/usr/bin/c++}"
ABI_INC="$RADIANCE_DIR/abi"
OUT_DIR="$NATIVE_DIR/dist/kernels"
BUILD_DIR="$SCRIPT_DIR/build"

mkdir -p "$OUT_DIR" "$BUILD_DIR"

echo "[1/5] Compiling photon_r4d_ref.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_ref.cpp" -o "$BUILD_DIR/photon_r4d_ref.o"

echo "[2/5] Compiling photon_r4d_exports.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_exports.cpp" -o "$BUILD_DIR/photon_r4d_exports.o"

echo "[3/5] Compiling photon_r4d_kernels.hip ($GPU_ARCH) ..."
"$HIPCC" --offload-arch="$GPU_ARCH" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -I"$ABI_INC" -I"$SCRIPT_DIR" \
  -c "$SCRIPT_DIR/photon_r4d_kernels.hip" -o "$BUILD_DIR/photon_r4d_kernels.o"

echo "[4/5] Compiling test_photon_r4d.cpp ..."
"$CXX" -std=c++20 -O3 -fPIC -ffp-contract=off \
  -DPHOTON_R4D_WITH_DEVICE=1 -D__HIP_PLATFORM_AMD__ \
  -I"$ABI_INC" -I"$SCRIPT_DIR" -I"$ROCM_DIR/include" \
  -c "$SCRIPT_DIR/test_photon_r4d.cpp" -o "$BUILD_DIR/test_photon_r4d.o"

echo "[5/5] Linking dist/kernels/photon_r4d.so and test_photon_r4d ..."
"$HIPCC" --offload-arch="$GPU_ARCH" -shared -fPIC \
  "$BUILD_DIR/photon_r4d_ref.o" \
  "$BUILD_DIR/photon_r4d_exports.o" \
  "$BUILD_DIR/photon_r4d_kernels.o" \
  -Wl,-rpath,"$ROCM_DIR/lib" \
  -o "$OUT_DIR/photon_r4d.so"

"$HIPCC" --offload-arch="$GPU_ARCH" \
  "$BUILD_DIR/test_photon_r4d.o" \
  "$BUILD_DIR/photon_r4d_ref.o" \
  "$BUILD_DIR/photon_r4d_kernels.o" \
  -Wl,-rpath,"$ROCM_DIR/lib" \
  -o "$BUILD_DIR/test_photon_r4d"

echo "Built: $OUT_DIR/photon_r4d.so"
echo "Built: $BUILD_DIR/test_photon_r4d"
