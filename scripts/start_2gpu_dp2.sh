#!/usr/bin/env bash
# Launch Profile 3: 2x R9700 DP=2 (GPU 0 :8187 + GPU 1 :8188) + PHOTON-R4D + load-balanced PHOTON-Ω proxy
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_2gpu_dp2.sh" "1" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-cpu_256}"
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
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_dp2_gpu0.yaml" \
  > /tmp/photon_r9700_dp2_g0.log 2>&1 &
PID0=$!
PIDS+=("$PID0")

HIP_VISIBLE_DEVICES=1 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_dp2_gpu1.yaml" \
  > /tmp/photon_r9700_dp2_g1.log 2>&1 &
PID1=$!
PIDS+=("$PID1")

photon_wait_radiance 8187 "$PID0" /tmp/photon_r9700_dp2_g0.log 180 "start_2gpu_dp2:gpu0"
photon_wait_radiance 8188 "$PID1" /tmp/photon_r9700_dp2_g1.log 180 "start_2gpu_dp2:gpu1"

if [ "$PHOTON_PROXY" = "1" ]; then
  PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187,http://127.0.0.1:8188 \
    --backend "$CHUNKER_BACKEND" \
    "${PHOTON_PROXY_EXTRA_ARGS[@]}" &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$PID0" "$PID1"
fi
