#!/usr/bin/env bash
# Launch Profile 1b: 1x R9700 Max-Quality (w4nl-i8trunk-df2, INT8 trunk + 4-bit MoE) + PHOTON-Ω proxy on :8200
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$ROOT/.env.local" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
fi

PROXY_HOST="${PHOTON_HOST:-127.0.0.1}"
PROXY_PORT="${PHOTON_PORT:-8200}"
CHUNKER_BACKEND="${PHOTON_BACKEND:-gpu_256}"
RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export RADIANCE_HOME="${RADIANCE_HOME:-/path/to/radiance_home}"
export LD_LIBRARY_PATH="$RADIANCE_HOME/kernels${ROCM_LIB_PATH:+:$ROCM_LIB_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -z "${RADIANCE_API_KEY:-}" ] && [ -n "${RADIANCE_KEY_FILE:-}" ] && [ -f "$RADIANCE_KEY_FILE" ]; then
  export RADIANCE_API_KEY="$(jq -r .api_key "$RADIANCE_KEY_FILE")"
fi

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

for i in $(seq 1 120); do
  if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} http://127.0.0.1:8187/v1/models >/dev/null 2>&1; then
    echo "[start_1gpu_maxquality] Radiance GPU0 ready (${i}s)"
    break
  fi
  kill -0 "$RAD_PID" 2>/dev/null || { echo "Radiance died"; tail -n 30 /tmp/photon_r9700_1gpu_w4nl_rad.log; exit 1; }
  sleep 1
done

HIP_VISIBLE_DEVICES=0 PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
  --host "$PROXY_HOST" --port "$PROXY_PORT" \
  --backends http://127.0.0.1:8187 \
  --backend "$CHUNKER_BACKEND" &
PROXY_PID=$!
PIDS+=("$PROXY_PID")
wait "$PROXY_PID"
