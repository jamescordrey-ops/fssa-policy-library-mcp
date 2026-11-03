#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PORT="${SARA_MCP_PORT:-8401}"
exec python3 src/server.py --db data/sara.db --transport http --port "$PORT"
