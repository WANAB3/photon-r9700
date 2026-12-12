#!/usr/bin/env bash
# Launch 1x R9700 TP=1 Qwen3.8-Flash-Next IQR-V4 (AVX-512 Hybrid MoE + BF16 KV + PHOTON-R4D + RheoSampling MTP)
# Usage:
#   ./scripts/start_1gpu_flashnext_photon.sh [--lv 0|1|2] [--no-photon] [--proxy]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_1gpu_flashnext_photon.sh" "0" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-cpu_256}"
photon_setup_env

export RADIANCE_XP_DISABLE="${RADIANCE_XP_DISABLE:-1}"
export RADIANCE_CPU_HYBRID_MOE="${RADIANCE_CPU_HYBRID_MOE:-3}"
export RADIANCE_CPU_HYBRID_PCIE_FRAC="${RADIANCE_CPU_HYBRID_PCIE_FRAC:-0.35}"
export RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC="${RADIANCE_CPU_HYBRID_DOWN_PCIE_FRAC:-0.35}"
export RADIANCE_HEAT_PROFILE_PRIOR="${RADIANCE_HEAT_PROFILE_PRIOR:-8}"
export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=9,d=3,bq=0.18,fq=0.60,gtree=1,qsa=2051}"

echo $$ > /tmp/photon_r9700_1gpu_flashnext.pid

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

HIP_VISIBLE_DEVICES=0 \
  "$RADIANCE_BIN" --config "$ROOT/configs/1gpu_flashnext_photon.yaml" \
  > /tmp/photon_r9700_1gpu_flashnext_rad.log 2>&1 &
RAD_PID=$!
PIDS+=("$RAD_PID")

photon_wait_radiance 8187 "$RAD_PID" /tmp/photon_r9700_1gpu_flashnext_rad.log 240 "start_1gpu_flashnext_photon"

if [ "$PHOTON_PROXY" = "1" ]; then
  PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187 \
    --backend "$CHUNKER_BACKEND" \
    --force-model qwen3.8-flash-next \
    "${PHOTON_PROXY_EXTRA_ARGS[@]}" &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$RAD_PID"
fi
