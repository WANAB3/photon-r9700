#!/usr/bin/env bash
# Launch Profile 1b: 1x R9700 Max-Quality (w4nl-i8trunk-df2, INT8 trunk + 4-bit MoE) + PHOTON-R4D + optional proxy
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_1gpu_maxquality.sh" "1" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-gpu_256}"
photon_setup_env

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

HIP_VISIBLE_DEVICES=0 \
  "$RADIANCE_BIN" --config "$ROOT/configs/1gpu_maxquality_w4nl.yaml" \
  > /tmp/photon_r9700_1gpu_w4nl_rad.log 2>&1 &
RAD_PID=$!
PIDS+=("$RAD_PID")

photon_wait_radiance 8187 "$RAD_PID" /tmp/photon_r9700_1gpu_w4nl_rad.log 180 "start_1gpu_maxquality"

if [ "$PHOTON_PROXY" = "1" ]; then
  HIP_VISIBLE_DEVICES=0 PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187 \
    --backend "$CHUNKER_BACKEND" \
    "${PHOTON_PROXY_EXTRA_ARGS[@]}" &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$RAD_PID"
fi
