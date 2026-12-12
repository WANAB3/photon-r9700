#!/usr/bin/env bash
# Run the full offline repository integrity, chunker & async proxy test suite (0 GPUs, 0 model weights required).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONPATH="$ROOT" "$PYTHON_BIN" -m unittest discover -s tests -v
