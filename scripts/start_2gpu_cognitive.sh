#!/usr/bin/env bash
# Launch Adaptive 2-GPU Cognitive Proxy + Dual-Phase Temp Annealing:
#   GPU 0 (:8187) = Scout (T=1, fast speculative, prefix-cache 4 GiB) + PHOTON-R4D
#   GPU 1 (:8188) = Thinker (Looped T=3 core 12..28, prefix-cache 4 GiB) + PHOTON-R4D
#   Proxy (:8200) = PHOTON-Ω Adaptive Cognitive Proxy
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=scripts/lib_photon_env.sh
source "$SCRIPT_DIR/lib_photon_env.sh"

photon_load_dotenv
photon_parse_common_args "start_2gpu_cognitive.sh" "1" "$@"
CHUNKER_BACKEND="${PHOTON_BACKEND:-gpu_256}"
THINK_TEMP="${PHOTON_THINK_TEMP:-0.75}"
ANSWER_TEMP="${PHOTON_ANSWER_TEMP:-0.0}"
THINK_BUDGET="${PHOTON_THINK_BUDGET:-512}"
LOOP_ADAPTER="${RADIANCE_LOOP_ADAPTER:-/path/to/adapters/looped-default-t3}"
photon_setup_env

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# GPU 0: Scout (T=1)
HIP_VISIBLE_DEVICES=0 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_cog_scout.yaml" \
  > /tmp/photon_r9700_cog_scout.log 2>&1 &
PID0=$!
PIDS+=("$PID0")

# GPU 1: Thinker (Looped T=3)
HIP_VISIBLE_DEVICES=1 \
  RADIANCE_LOOP_ADAPTER="$LOOP_ADAPTER" \
  RADIANCE_LOOP_DEPTH=3 \
  RADIANCE_LOOP_CD_OMEGA=0.0 \
  "$RADIANCE_BIN" --config "$ROOT/configs/2gpu_cog_thinker.yaml" \
  > /tmp/photon_r9700_cog_thinker.log 2>&1 &
PID1=$!
PIDS+=("$PID1")

photon_wait_radiance 8187 "$PID0" /tmp/photon_r9700_cog_scout.log 180 "start_2gpu_cognitive:scout"
photon_wait_radiance 8188 "$PID1" /tmp/photon_r9700_cog_thinker.log 180 "start_2gpu_cognitive:thinker"

if [ "$PHOTON_PROXY" = "1" ]; then
  HIP_VISIBLE_DEVICES=0 PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
    --host "$PROXY_HOST" --port "$PROXY_PORT" \
    --backends http://127.0.0.1:8187,http://127.0.0.1:8188 \
    --scout-url http://127.0.0.1:8187 \
    --thinker-url http://127.0.0.1:8188 \
    --backend "$CHUNKER_BACKEND" \
    --cognitive-mode auto \
    --think-temp "$THINK_TEMP" \
    --answer-temp "$ANSWER_TEMP" \
    --think-budget "$THINK_BUDGET" \
    "${PHOTON_PROXY_EXTRA_ARGS[@]}" &
  PROXY_PID=$!
  PIDS+=("$PROXY_PID")
  wait "$PROXY_PID"
else
  wait "$PID0" "$PID1"
fi
