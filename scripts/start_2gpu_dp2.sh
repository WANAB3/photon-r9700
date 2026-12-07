#!/usr/bin/env bash
# Launch Profile 3: 2x R9700 DP=2 (GPU 0 :8187 + GPU 1 :8188) + load-balanced PHOTON-Ω proxy on :8200
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$ROOT/.env.local" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
fi

PROXY_HOST="${PHOTON_HOST:-127.0.0.1}"
PROXY_PORT="${PHOTON_PORT:-8200}"
CHUNKER_BACKEND="${PHOTON_BACKEND:-cpu_256}"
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
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_dp2_gpu0.yaml" \
  > /tmp/photon_r9700_dp2_g0.log 2>&1 &
PID0=$!
PIDS+=("$PID0")

HIP_VISIBLE_DEVICES=1 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_dp2_gpu1.yaml" \
  > /tmp/photon_r9700_dp2_g1.log 2>&1 &
PID1=$!
PIDS+=("$PID1")

for port in 8187 8188; do
  for i in $(seq 1 120); do
    if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[start_2gpu_dp2] Radiance :${port} ready (${i}s)"
      break
    fi
    sleep 1
  done
done

PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
  --host "$PROXY_HOST" --port "$PROXY_PORT" \
  --backends http://127.0.0.1:8187,http://127.0.0.1:8188 \
  --backend "$CHUNKER_BACKEND" &
PROXY_PID=$!
PIDS+=("$PROXY_PID")
wait "$PROXY_PID"
