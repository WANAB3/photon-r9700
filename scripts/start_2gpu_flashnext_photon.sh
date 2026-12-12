#!/usr/bin/env bash
# Launch photon-r9700 v1.1.0 Profile:
#   2x R9700 TP=2 (:8187) = Qwen3.8-Flash-Next IQR-V4 (BF16 KV, gqa=6) + PHOTON-R4D + RheoSampling MTP
# Usage:
#   ./scripts/start_2gpu_flashnext_photon.sh [--lv 0|1|2] [--no-photon] [--proxy]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$ROOT/.env.local" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.env.local"
fi

LV="${RADIANCE_LV:-0}"
PHOTON_R4D="${PHOTON_R4D:-1}"
PHOTON_PROXY="${PHOTON_PROXY:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --lv) LV="${2:?--lv requires 0, 1, or 2}"; shift 2 ;;
    --lv=*) LV="${1#*=}"; shift ;;
    --no-photon) PHOTON_R4D=0; shift ;;
    --proxy) PHOTON_PROXY=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--lv 0|1|2] [--no-photon] [--proxy]"
      echo "  --lv 0        Strictly lossless default (bit-identical <=2K)"
      echo "  --lv 1        Balanced opt-in speed preset (r9700x2-extreme)"
      echo "  --lv 2        Max-speed opt-in preset (r9700x2-extreme)"
      echo "  --no-photon   Disable in-engine PHOTON-R4D plugin overlay"
      echo "  --proxy       Also launch optional PHOTON-Ω text proxy on \$PHOTON_PORT"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

PROXY_HOST="${PHOTON_HOST:-127.0.0.1}"
PROXY_PORT="${PHOTON_PORT:-8200}"
CHUNKER_BACKEND="${PHOTON_BACKEND:-gpu_256}"
RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_RADIANCE_HOME="${RADIANCE_HOME:-/path/to/radiance_home}"

if [ -z "${RADIANCE_API_KEY:-}" ] && [ -n "${RADIANCE_KEY_FILE:-}" ] && [ -f "$RADIANCE_KEY_FILE" ]; then
  export RADIANCE_API_KEY="$(jq -r .api_key "$RADIANCE_KEY_FILE")"
fi

if [ "$PHOTON_R4D" = "1" ] && [ -f "$ROOT/native/dist/kernels/photon_r4d.so" ]; then
  export RADIANCE_HOME="$ROOT/native/dist:$BASE_RADIANCE_HOME"
  export LD_LIBRARY_PATH="$ROOT/native/dist/kernels:$BASE_RADIANCE_HOME/kernels${ROCM_LIB_PATH:+:$ROCM_LIB_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export RADIANCE_PHOTON_KV="${RADIANCE_PHOTON_KV:-1}"
  export RADIANCE_PHOTON_SINK="${RADIANCE_PHOTON_SINK:-128}"
  export RADIANCE_PHOTON_RECENT="${RADIANCE_PHOTON_RECENT:-512}"
  export RADIANCE_PHOTON_UNFOLD="${RADIANCE_PHOTON_UNFOLD:-22}"
  export RADIANCE_PHOTON_BG="${RADIANCE_PHOTON_BG:-1}"
  export RADIANCE_PHOTON_CUMULANT="${RADIANCE_PHOTON_CUMULANT:-1}"
else
  export RADIANCE_HOME="$BASE_RADIANCE_HOME"
  export LD_LIBRARY_PATH="$BASE_RADIANCE_HOME/kernels${ROCM_LIB_PATH:+:$ROCM_LIB_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export RADIANCE_PHOTON_KV=0
fi

export RADIANCE_MTP_TREE="${RADIANCE_MTP_TREE:-rheo:w=2,b=8,d=2,bq=0.20,fq=0.55}"

unset RADIANCE_VERIFY_TOL RADIANCE_VERIFY_ENTROPY RADIANCE_QSA_TOPK RADIANCE_MOE_PRUNE RADIANCE_MTP_MOE_TOPK RADIANCE_DRAFT_HEAD_VOCAB || true
case "$LV" in
  0) ;;
  1)
    export RADIANCE_VERIFY_TOL=0.45
    export RADIANCE_VERIFY_ENTROPY=1
    export RADIANCE_MOE_PRUNE="7,9,0.02,0.095"
    ;;
  2)
    export RADIANCE_VERIFY_TOL=0.65
    export RADIANCE_VERIFY_ENTROPY=1
    export RADIANCE_MOE_PRUNE="6,8,0.025,0.12"
    ;;
  *) echo "Unsupported --lv value: $LV (expected 0, 1, or 2)" >&2; exit 2 ;;
esac

echo $$ > /tmp/photon_r9700_flashnext.pid

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

HIP_VISIBLE_DEVICES=0,1 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_flashnext_photon.yaml" \
  > /tmp/photon_r9700_flashnext_rad.log 2>&1 &
RAD_PID=$!
PIDS+=("$RAD_PID")

for i in $(seq 1 180); do
  if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} http://127.0.0.1:8187/v1/models >/dev/null 2>&1; then
    echo "[start_2gpu_flashnext_photon] Radiance TP=2 Flash-Next ready (${i}s, Lv=$LV, PHOTON_R4D=$PHOTON_R4D)"
    break
  fi
  kill -0 "$RAD_PID" 2>/dev/null || { echo "Radiance died"; tail -n 40 /tmp/photon_r9700_flashnext_rad.log; exit 1; }
  sleep 1
done

if [ "$PHOTON_PROXY" = "1" ]; then
  PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187 \
    --backend "$CHUNKER_BACKEND" \
    --force-model qwen3.8-flash-next \
    ${PHOTON_TOKENIZER:+--tokenizer "$PHOTON_TOKENIZER"} \
    ${PHOTON_EMBED:+--embed "$PHOTON_EMBED"} &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$RAD_PID"
fi
