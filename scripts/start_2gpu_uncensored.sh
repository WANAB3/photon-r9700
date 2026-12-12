#!/usr/bin/env bash
# Launch 2x R9700 TP=2 Qwen4-35B-A3B-Uncensored IQ8R + DFlash2 + PHOTON-R4D + optional PHOTON-Ω proxy
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_2gpu_uncensored.sh" "1" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-gpu_256}"
COG_MODE="${PHOTON_COG_MODE:-off}"
THINK_TEMP="${PHOTON_THINK_TEMP:-0.75}"
ANSWER_TEMP="${PHOTON_ANSWER_TEMP:-0.0}"
THINK_BUDGET="${PHOTON_THINK_BUDGET:-512}"
photon_setup_env

echo $$ > /tmp/photon_r9700_uncensored.pid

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

photon_wait_radiance 8187 "$RAD_PID" /tmp/photon_r9700_uncensored_rad.log 180 "start_2gpu_uncensored"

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
    "${PHOTON_PROXY_EXTRA_ARGS[@]}" &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$RAD_PID"
fi
