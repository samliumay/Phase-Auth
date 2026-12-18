#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
    echo "[phase-auth-demo] Creating isolated uv virtual environment in $SCRIPT_DIR/.venv..."
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
fi

PORT="${PHASE_AUTH_DEMO_PORT:-7860}"
HOST="${PHASE_AUTH_DEMO_HOST:-127.0.0.1}"

echo "[phase-auth-demo] Launching Phase-Auth Interactive Demo on http://${HOST}:${PORT}"
exec .venv/bin/python app.py --host "$HOST" --port "$PORT" "$@"
