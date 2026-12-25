#!/usr/bin/env bash
# InfiniEvoAgent v5.4 stop_model.sh — verify process identity, terminate PGID, and confirm full release
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
LOG_DIR="${MODEL_LOG_DIR:-$REPO_ROOT/.runtime/server}"
PID_FILE="$LOG_DIR/server.pid"

if [ ! -f "$PID_FILE" ]; then
  exit 0
fi
PID="$(cat "$PID_FILE" 2>/dev/null || true)"
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  CMD="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
  if echo "$CMD" | grep -q "infinilm.server.inference_server"; then
    kill -TERM -- "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 -- "-$PID" 2>/dev/null || kill -0 "$PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 -- "-$PID" 2>/dev/null || kill -0 "$PID" 2>/dev/null; then
      kill -KILL -- "-$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null || true
      sleep 1
    fi
    if kill -0 -- "-$PID" 2>/dev/null || kill -0 "$PID" 2>/dev/null; then
      echo "stop_model.sh: ERROR process group -$PID still alive after SIGKILL" >&2
      exit 1
    fi
  else
    echo "stop_model.sh: stale PID $PID does not match inference_server; skipping kill" >&2
  fi
fi
rm -f "$PID_FILE"
