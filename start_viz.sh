#!/usr/bin/env bash
# Start the dashboard on http://127.0.0.1:8765/ (localhost only). Ctrl+C stops it.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
py=""
for c in "$root/.venv/bin/python" "$(dirname "$root")/.venv/bin/python"; do
    if [ -x "$c" ]; then py="$c"; break; fi
done
[ -n "$py" ] || { echo "venv python not found. Run ./setup.sh first." >&2; exit 1; }
mkdir -p library/results
port="${PORT:-8765}"
echo "Dashboard server on http://127.0.0.1:$port/  (localhost only). Ctrl+C to stop."
exec "$py" viz_server.py --host 127.0.0.1 --port "$port"
