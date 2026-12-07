#!/usr/bin/env bash
# Launch Adaptive 2-GPU Cognitive Proxy + Dual-Phase Temp Annealing:
#   GPU 0 (:8187) = Scout (T=1, fast speculative, prefix-cache 4 GiB)
#   GPU 1 (:8188) = Thinker (Looped T=3 core 12..28, prefix-cache 4 GiB)
#   Proxy (:8200) = PHOTON-Ω v0.3 Adaptive Cognitive Proxy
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
THINK_TEMP="${PHOTON_THINK_TEMP:-0.75}"
ANSWER_TEMP="${PHOTON_ANSWER_TEMP:-0.0}"
THINK_BUDGET="${PHOTON_THINK_BUDGET:-512}"
RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOOP_ADAPTER="${RADIANCE_LOOP_ADAPTER:-/path/to/adapters/looped-default-t3}"

export RADIANCE_HOME="${RADIANCE_HOME:-/path/to/radiance_home}"
export LD_LIBRARY_PATH="$RADIANCE_HOME/kernels${ROCM_LIB_PATH:+:$ROCM_LIB_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -z "${RADIANCE_API_KEY:-}" ] && [ -n "${RADIANCE_KEY_FILE:-}" ] && [ -f "$RADIANCE_KEY_FILE" ]; then
  export RADIANCE_API_KEY="$(jq -r .api_key "$RADIANCE_KEY_FILE")"
fi
unset RADIANCE_VERIFY_TOL RADIANCE_VERIFY_ENTROPY RADIANCE_QSA_TOPK RADIANCE_MOE_PRUNE RADIANCE_MTP_MOE_TOPK RADIANCE_DRAFT_HEAD_VOCAB || true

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

for port in 8187 8188; do
  for i in $(seq 1 120); do
    if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[start_2gpu_cognitive] Radiance :${port} ready (${i}s)"
      break
    fi
    sleep 1
  done
done

PYTHONPATH="$ROOT" "$PYTHON_BIN" -m photon_r9700.proxy \
  --host "$PROXY_HOST" --port "$PROXY_PORT" \
  --backends http://127.0.0.1:8187,http://127.0.0.1:8188 \
  --scout-url http://127.0.0.1:8187 \
  --thinker-url http://127.0.0.1:8188 \
  --backend "$CHUNKER_BACKEND" \
  --cognitive-mode auto \
  --think-temp "$THINK_TEMP" \
  --answer-temp "$ANSWER_TEMP" \
  --think-budget "$THINK_BUDGET" &
PROXY_PID=$!
PIDS+=("$PROXY_PID")
wait "$PROXY_PID"
