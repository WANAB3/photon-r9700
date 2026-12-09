#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export RADIANCE_DIR="${RADIANCE_DIR:?Set RADIANCE_DIR to your Radiance 2.5 source tree}"
export ROCM_DIR="${ROCM_DIR:?Set ROCM_DIR to your ROCm SDK root (containing bin/hipcc)}"
export GPU_ARCH="${GPU_ARCH:-gfx1201}"

"$SCRIPT_DIR/photon_r4d/build.sh"
"$SCRIPT_DIR/arch/build.sh"

echo ""
echo "All PHOTON-R4D plugins built under: $SCRIPT_DIR/dist/"
echo "Run with:"
echo "  RADIANCE_HOME=\"$SCRIPT_DIR/dist:\$RADIANCE_DIR/build/radiance_home\" \\"
echo "  RADIANCE_PHOTON_KV=1 radiance --config <config.yaml>"
