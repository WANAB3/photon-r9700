#!/usr/bin/env bash
# Launch Profile 2: 2x R9700 (GPU 0+1 TP=2) FP8 + Looped T=3 + PHOTON-R4D + optional PHOTON-Ω proxy
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_2gpu_fp8_looped.sh" "1" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-cpu_256}"
photon_setup_env

export RADIANCE_LOOP_ADAPTER="${RADIANCE_LOOP_ADAPTER:-/path/to/adapters/looped-default-t3}"
export RADIANCE_LOOP_DEPTH="${RADIANCE_LOOP_DEPTH:-3}"
export RADIANCE_LOOP_CD_OMEGA="${RADIANCE_LOOP_CD_OMEGA:-0.0}"
export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=8,d=2,bq=0.20,fq=0.55}"

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

HIP_VISIBLE_DEVICES=0,1 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_fp8_looped_t3.yaml" \
  > /tmp/photon_r9700_fp8_loop.log 2>&1 &
RAD_PID=$!
PIDS+=("$RAD_PID")

photon_wait_radiance 8187 "$RAD_PID" /tmp/photon_r9700_fp8_loop.log 180 "start_2gpu_fp8_looped"

if [ "$PHOTON_PROXY" = "1" ]; then
  PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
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
