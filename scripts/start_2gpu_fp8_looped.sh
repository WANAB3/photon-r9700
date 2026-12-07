#!/usr/bin/env bash
# Launch Profile 2: 2x R9700 (GPU 0+1 TP=2) FP8 + Looped T=3 + PHOTON-Ω proxy on :8200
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
unset RADIANCE_VERIFY_TOL RADIANCE_VERIFY_ENTROPY RADIANCE_QSA_TOPK RADIANCE_MOE_PRUNE RADIANCE_MTP_MOE_TOPK RADIANCE_DRAFT_HEAD_VOCAB || true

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

for i in $(seq 1 180); do
  if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} http://127.0.0.1:8187/v1/models >/dev/null 2>&1; then
    echo "[start_2gpu_fp8_looped] Radiance TP=2 FP8 Looped T=3 ready (${i}s)"
    break
  fi
  kill -0 "$RAD_PID" 2>/dev/null || { echo "Radiance died"; tail -n 40 /tmp/photon_r9700_fp8_loop.log; exit 1; }
  sleep 1
done

PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
  --host "$PROXY_HOST" --port "$PROXY_PORT" \
  --backends http://127.0.0.1:8187 \
  --backend "$CHUNKER_BACKEND" &
PROXY_PID=$!
PIDS+=("$PROXY_PID")
wait "$PROXY_PID"
