#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
NATIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RADIANCE_DIR="${RADIANCE_DIR:?Set RADIANCE_DIR to your Radiance 2.5 - 2.9+ source tree}"
CXX="${CXX:-c++}"

OUT_DIR="$NATIVE_DIR/dist/architectures"
BUILD_DIR="$SCRIPT_DIR/build"
INC_DIR="$BUILD_DIR/inc"

mkdir -p "$OUT_DIR" "$BUILD_DIR" "$INC_DIR"
ln -sfn "$RADIANCE_DIR/arch/common" "$INC_DIR/arch"

ABI_HDR="$RADIANCE_DIR/abi/rad_abi.h"
if [ ! -f "$ABI_HDR" ]; then
  echo "Missing $ABI_HDR" >&2
  exit 1
fi

ABI_VER="$(awk '/^#define[[:space:]]+RAD_ABI_VERSION[[:space:]]+/ { gsub(/[^0-9]/, "", $3); print $3; exit }' "$ABI_HDR")"
ABI_VER="${ABI_VER:-47}"

if [ "$ABI_VER" -ge 50 ] && [ -f "$SCRIPT_DIR/v29/qwen4exp_fp8.cpp" ]; then
  ARCH_SRC="$SCRIPT_DIR/v29/qwen4exp_fp8.cpp"
  ARCH_INC=("-I$SCRIPT_DIR/v29" "-I$RADIANCE_DIR/arch/qwen4exp_fp8")
  VARIANT="v2.9+ (RAD_ABI_VERSION=${ABI_VER}: op_qkv_multi, hc_write_read, direct GGUF)"
else
  ARCH_SRC="$SCRIPT_DIR/qwen4exp_fp8.cpp"
  ARCH_INC=("-I$SCRIPT_DIR")
  VARIANT="v2.5 (RAD_ABI_VERSION=${ABI_VER}: r9700x2-extreme compatible)"
fi

UNDEF_FLAGS=()
if [ "$(uname -s)" = "Darwin" ]; then
  UNDEF_FLAGS=("-Wl,-undefined,dynamic_lookup")
fi

echo "[1/1] Compiling dist/architectures/qwen4exp_fp8.so [$VARIANT] ..."
"$CXX" -std=c++20 -O3 -fPIC -shared \
  "${UNDEF_FLAGS[@]}" \
  "${ARCH_INC[@]}" \
  -I"$INC_DIR" \
  -I"$RADIANCE_DIR/arch/common" \
  -I"$RADIANCE_DIR/abi" \
  "$ARCH_SRC" \
  -o "$OUT_DIR/qwen4exp_fp8.so"

echo "Built: $OUT_DIR/qwen4exp_fp8.so ($VARIANT)"
