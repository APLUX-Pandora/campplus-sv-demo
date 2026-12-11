#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${DEMO_DIR}/.." && pwd)"

HOST="0.0.0.0"
PORT="7860"
MODEL_DIR="${ROOT_DIR}/models"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash demo/run.sh [--host 0.0.0.0] [--port 7860] [--model-dir models]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PYTHON_BIN="python3"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
fi

export CAMPPLUS_MODEL_DIR="${MODEL_DIR}"
export CAMPPLUS_ASSETS_DIR="${ROOT_DIR}/examples/assets"

echo "Starting CAM++ Speaker Verification Web Demo on http://${HOST}:${PORT}/ (model: ${MODEL_DIR})"
exec "${PYTHON_BIN}" -m uvicorn app:app --app-dir "${DEMO_DIR}" --host "${HOST}" --port "${PORT}"
