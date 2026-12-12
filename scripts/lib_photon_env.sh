#!/usr/bin/env bash
# Shared environment, plugin overlay, preset & health-check helpers for photon-r9700 launchers.
# Sourced by scripts/start_*.sh after setting SCRIPT_DIR and ROOT.

photon_load_dotenv() {
  if [ -f "$ROOT/.env.local" ]; then
    # shellcheck disable=SC1091
    source "$ROOT/.env.local"
  fi
}

photon_parse_common_args() {
  local script_name="$1"
  local default_proxy="$2"
  shift 2

  LV="${RADIANCE_LV:-0}"
  PHOTON_R4D="${PHOTON_R4D:-1}"
  PHOTON_PROXY="${PHOTON_PROXY:-$default_proxy}"

  while [ $# -gt 0 ]; do
    case "$1" in
      --lv) LV="${2:?--lv requires 0, 1, or 2}"; shift 2 ;;
      --lv=*) LV="${1#*=}"; shift ;;
      --no-photon) PHOTON_R4D=0; shift ;;
      --photon) PHOTON_R4D=1; shift ;;
      --proxy) PHOTON_PROXY=1; shift ;;
      --no-proxy) PHOTON_PROXY=0; shift ;;
      -h|--help)
        echo "Usage: $script_name [--lv 0|1|2] [--photon|--no-photon] [--proxy|--no-proxy]"
        echo "  --lv 0         Strictly lossless default (bit-identical <=2K)"
        echo "  --lv 1         Balanced opt-in speed preset (r9700x2-extreme)"
        echo "  --lv 2         Max-speed opt-in preset (r9700x2-extreme)"
        echo "  --no-photon    Disable in-engine PHOTON-R4D plugin overlay"
        echo "  --proxy        Enable PHOTON-Omega HTTP proxy on \$PHOTON_PORT (default: $default_proxy)"
        echo "  --no-proxy     Serve Radiance directly without PHOTON-Omega HTTP proxy"
        exit 0 ;;
      *) echo "[$script_name] Unknown option: $1" >&2; exit 2 ;;
    esac
  done
}

photon_setup_env() {
  PROXY_HOST="${PHOTON_HOST:-127.0.0.1}"
  PROXY_PORT="${PHOTON_PORT:-8200}"
  RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
  PYTHON_BIN="${PYTHON_BIN:-python3}"
  BASE_RADIANCE_HOME="${RADIANCE_HOME:-/path/to/radiance_home}"

  if [ -z "${RADIANCE_API_KEY:-}" ] && [ -n "${RADIANCE_KEY_FILE:-}" ] && [ -f "$RADIANCE_KEY_FILE" ]; then
    if command -v jq >/dev/null 2>&1; then
      export RADIANCE_API_KEY="$(jq -r .api_key "$RADIANCE_KEY_FILE")"
    else
      export RADIANCE_API_KEY="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["api_key"])' "$RADIANCE_KEY_FILE")"
    fi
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
    *) echo "Unsupported RADIANCE_LV / --lv value: $LV (expected 0, 1, or 2)" >&2; exit 2 ;;
  esac

  PHOTON_PROXY_EXTRA_ARGS=()
  if [ -n "${PHOTON_TOKENIZER:-}" ]; then
    PHOTON_PROXY_EXTRA_ARGS+=(--tokenizer "$PHOTON_TOKENIZER")
  fi
  if [ -n "${PHOTON_EMBED:-}" ]; then
    PHOTON_PROXY_EXTRA_ARGS+=(--embed "$PHOTON_EMBED")
  fi
}

photon_wait_radiance() {
  local port="$1"
  local pid="$2"
  local log_file="$3"
  local timeout_s="$4"
  local tag="$5"

  for i in $(seq 1 "$timeout_s"); do
    if curl -fsS ${RADIANCE_API_KEY:+-H "Authorization: Bearer $RADIANCE_API_KEY"} "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[$tag] Radiance :${port} ready (${i}s, Lv=$LV, PHOTON_R4D=$PHOTON_R4D)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[$tag] Radiance (:${port}) exited early; last 40 log lines ($log_file):" >&2
      tail -n 40 "$log_file" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "[$tag] Timed out after ${timeout_s}s waiting for Radiance :${port} ($log_file)" >&2
  tail -n 40 "$log_file" >&2 || true
  return 1
}
