#!/usr/bin/env sh
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/drumsmcp/torch}"
export HF_HOME="${HF_HOME:-$HOME/.cache/drumsmcp/hf}"
export DRUMSMCP_AUDIO_ROOT="${DRUMSMCP_AUDIO_ROOT:-$HOME/Bitwig Studio/Projects/New 1/recordings}"
export DRUMSMCP_DSP_WORK_DIR="${DRUMSMCP_DSP_WORK_DIR:-/tmp/drumsmcp-dsp}"
export DRUMSMCP_BASE_URL="${DRUMSMCP_BASE_URL:-http://127.0.0.1:8182}"
exec "$DIR/.venv/bin/python" "$DIR/server.py"
