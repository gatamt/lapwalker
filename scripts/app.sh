#!/bin/bash
# The training app's server, in the background.
#
#   scripts/app.sh start [--open]   start it (and open the page in the default browser)
#   scripts/app.sh stop             stop it
#   scripts/app.sh status           whether it answers
#
# The page is http://127.0.0.1:8790. It shows the runs in runs/. Set PORT for another port, RUNS for another
# runs folder and PYTHON for a Python with numpy (by default .venv/bin/python, else python3).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS="${RUNS:-$ROOT/runs}"
PORT="${PORT:-8790}"
URL="http://127.0.0.1:$PORT"
PIDFILE="$RUNS/.app.pid"

die() { echo "app.sh: $*" >&2; exit 1; }
answers() { curl -s -o /dev/null --max-time 1 "$URL/api/runs"; }

python_with_numpy() {
  local py="${PYTHON:-}"
  if [ -z "$py" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then py="$ROOT/.venv/bin/python"; else py="python3"; fi
  fi
  "$py" -c 'import numpy' 2>/dev/null || die "the app needs a Python with numpy ($py has none). See Requirements in README.md"
  echo "$py"
}

start() {
  if answers; then
    echo "the app answers on $URL"
  else
    local py
    py="$(python_with_numpy)"
    mkdir -p "$RUNS"
    PYTHONDONTWRITEBYTECODE=1 nohup "$py" "$ROOT/app/server.py" --runs "$RUNS" --port "$PORT" > "$RUNS/.app.log" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 50); do answers && break; sleep 0.1; done
    answers || { cat "$RUNS/.app.log" >&2; die "the server did not start (its output is above)"; }
    echo "the app runs on $URL"
  fi
  if [ "${1:-}" = "--open" ]; then open "$URL"; fi
}

stop() {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")"
    rm -f "$PIDFILE"
    echo "stopped the app"
  else
    echo "the app is not running from here"
  fi
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  status) if answers; then echo "the app answers on $URL"; else echo "the app does not answer on $URL"; fi ;;
  *) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
