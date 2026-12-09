#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RADIANCE_DIR="${RADIANCE_DIR:?Set RADIANCE_DIR to your Radiance 2.5 source tree}"
CXX="${CXX:-/usr/bin/c++}"

OUT_DIR="$NATIVE_DIR/dist/architectures"
BUILD_DIR="$SCRIPT_DIR/build"
INC_DIR="$BUILD_DIR/inc"

mkdir -p "$OUT_DIR" "$BUILD_DIR" "$INC_DIR"
ln -sfn "$RADIANCE_DIR/arch/common" "$INC_DIR/arch"

echo "[1/1] Compiling dist/architectures/qwen4exp_fp8.so ..."
"$CXX" -std=c++20 -O3 -fPIC -shared \
  -I"$SCRIPT_DIR" \
  -I"$INC_DIR" \
  -I"$RADIANCE_DIR/arch/common" \
  -I"$RADIANCE_DIR/abi" \
  "$SCRIPT_DIR/qwen4exp_fp8.cpp" \
  -o "$OUT_DIR/qwen4exp_fp8.so"

echo "Built: $OUT_DIR/qwen4exp_fp8.so"
