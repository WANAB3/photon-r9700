#!/usr/bin/env bash
# Launch photon-r9700 v1.1.0 Uncensored Profile:
#   2x R9700 TP=2 (:8187) = Qwen4-35B-A3B-Uncensored IQ8R + DFlash2 + PHOTON-R4D (in-engine)
#   Optional Proxy (:8200) = PHOTON-Ω (4-Zone Static Arena, 64-bit UTF-8 Byte-Engram, Hopfield)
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
PHOTON_R4D="${PHOTON_R4D:-1}"
PHOTON_PROXY="${PHOTON_PROXY:-1}"
LV="${RADIANCE_LV:-0}"
COG_MODE="${PHOTON_COG_MODE:-off}"
THINK_TEMP="${PHOTON_THINK_TEMP:-0.75}"
ANSWER_TEMP="${PHOTON_ANSWER_TEMP:-0.0}"
THINK_BUDGET="${PHOTON_THINK_BUDGET:-512}"
RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_RADIANCE_HOME="${RADIANCE_HOME:-/path/to/radiance_home}"
echo $$ > /tmp/photon_r9700_uncensored.pid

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
  *) echo "Unsupported RADIANCE_LV: $LV (expected 0, 1, or 2)" >&2; exit 2 ;;
esac

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

HIP_VISIBLE_DEVICES=0,1 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_uncensored_iq8r.yaml" \
  > /tmp/photon_r9700_uncensored_rad.log 2>&1 &
RAD_PID=$!
PIDS+=("$RAD_PID")

for i in $(seq 1 150); do
  if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} http://127.0.0.1:8187/v1/models >/dev/null 2>&1; then
    echo "[start_2gpu_uncensored] Radiance TP=2 Uncensored IQ8R ready (${i}s, Lv=$LV, PHOTON_R4D=$PHOTON_R4D)"
    break
  fi
  kill -0 "$RAD_PID" 2>/dev/null || { echo "Radiance died"; tail -n 40 /tmp/photon_r9700_uncensored_rad.log; exit 1; }
  sleep 1
done

if [ "$PHOTON_PROXY" = "1" ]; then
  PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187 \
    --scout-url http://127.0.0.1:8187 \
    --thinker-url http://127.0.0.1:8187 \
    --backend "$CHUNKER_BACKEND" \
    --cognitive-mode "$COG_MODE" \
    --force-model qwen4-35b-a3b-uncensored-iq8r-df2 \
    --think-temp "$THINK_TEMP" \
    --answer-temp "$ANSWER_TEMP" \
    --think-budget "$THINK_BUDGET" \
    ${PHOTON_TOKENIZER:+--tokenizer "$PHOTON_TOKENIZER"} \
    ${PHOTON_EMBED:+--embed "$PHOTON_EMBED"} &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$RAD_PID"
fi
