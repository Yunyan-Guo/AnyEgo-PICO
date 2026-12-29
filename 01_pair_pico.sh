#!/usr/bin/env bash
# First-time PICO 4 Ultra USB pairing & APK installation.
# Connect PICO 4 Ultra via USB (with USB debugging enabled) and run once.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
  set -a; source "$SCRIPT_DIR/.env"; set +a
fi

CAPTURE_PYTHON="${CAPTURE_PYTHON:-$SCRIPT_DIR/.venv-capture/bin/python}"
if [ ! -x "$CAPTURE_PYTHON" ]; then
  CAPTURE_PYTHON="$(command -v python3)"
fi

BIND_ARGS=()
if [ -n "${BIND_IP:-}" ]; then
  BIND_ARGS=(--bind "$BIND_IP")
fi

export PYTHONUNBUFFERED=1
exec "$CAPTURE_PYTHON" "$SCRIPT_DIR/pico_pc_linux.py" --install "${BIND_ARGS[@]}" "$@"
