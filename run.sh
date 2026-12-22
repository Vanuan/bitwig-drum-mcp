#!/usr/bin/env sh
set -eu
DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export DRUMSMCP_BASE_URL="${DRUMSMCP_BASE_URL:-http://127.0.0.1:8182}"
exec "$DIR/.venv/bin/python" "$DIR/server.py"
