#!/usr/bin/env bash
# InfiniEvoAgent v4.7.0 start_model.sh — launch immutable self-deployed InfiniLM host serving engine (loopback only)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

MODEL_PATH="${HOST_MODEL_PATH:-${MODEL_PATH:?MODEL_PATH or HOST_MODEL_PATH must be set}}"
PORT="${PORT:-8120}"
DEVICE="${DEVICE:-metax}"
DTYPE="${DTYPE:-bfloat16}"
CTX_LEN="${CTX_LEN:-16384}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
PARSER="${PARSER:-hermes}"
ATTN="${ATTN:-default}"
LOG_DIR="${MODEL_LOG_DIR:-$HERE/runtime}"
mkdir -p "$LOG_DIR"

if [ -f "$LOG_DIR/server.pid" ] && kill -0 "$(cat "$LOG_DIR/server.pid")" 2>/dev/null; then
  echo "start_model.sh: server already running (pid $(cat "$LOG_DIR/server.pid"))" >&2
  exit 1
fi

WORKDIR="${WORKDIR:-/data/contest/t4-agent-p2}"
HOST_E="${HOST_ENGINE_DIR:-${WORKDIR}/host_engine}"
HOST_W="${HOST_ENGINE_SRC:-$HOST_E/src/InfiniLM}"
HOST_PREFIX="${HOST_ENGINE_INSTALL:-${TARGET_DEPS_PREFIX:-${WORKDIR}/deps_install}}"
[ -d "$HOST_W/python" ] || { echo "start_model.sh: ERROR missing host InfiniLM source at $HOST_W/python (override HOST_ENGINE_DIR/HOST_ENGINE_SRC)" >&2; exit 2; }
[ -d "$HOST_PREFIX/lib" ] || { echo "start_model.sh: ERROR missing host InfiniLM install libs at $HOST_PREFIX/lib (override HOST_ENGINE_INSTALL)" >&2; exit 2; }

REPO_ROOT="$(cd "$HERE/.." && pwd)"
EVO_AGENT_DIR="${EVO_AGENT_DIR:-$REPO_ROOT}"
SMOKE_HELPER="${SMOKE_HELPER:-$HERE/wait_and_smoke_server.py}"
if [ ! -f "$SMOKE_HELPER" ] && [ -f "$REPO_ROOT/scripts/wait_and_smoke_server.py" ]; then
  SMOKE_HELPER="$REPO_ROOT/scripts/wait_and_smoke_server.py"
fi
if [ ! -f "$SMOKE_HELPER" ] && [ -f "$EVO_AGENT_DIR/scripts/wait_and_smoke_server.py" ]; then
  SMOKE_HELPER="$EVO_AGENT_DIR/scripts/wait_and_smoke_server.py"
fi
[ -f "$SMOKE_HELPER" ] || { echo "start_model.sh: ERROR missing wait_and_smoke_server.py at $SMOKE_HELPER" >&2; exit 2; }

TL="$("$PY" -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")' 2>/dev/null || true)"

# Record model weight SHA256 manifest (dereference symlinks via find -L)
WM="$LOG_DIR/weights.sha256"
WM_FP="# $MODEL_PATH | $(cd "$MODEL_PATH" && find -L . -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' \) -printf '%f:%s:%T@\n' | sort | sha256sum | cut -d' ' -f1)"
if [ ! -s "$WM" ] || [ "$(head -n1 "$WM" 2>/dev/null)" != "$WM_FP" ]; then
  { echo "$WM_FP"; (cd "$MODEL_PATH" && find -L . -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' \) -print0 | sort -z | xargs -0 sha256sum); } > "$WM.tmp"
  mv "$WM.tmp" "$WM"
fi

EXTRA_ARGS=()
if [ -n "${EXTRA_SERVER_FLAGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=(${EXTRA_SERVER_FLAGS})
fi

setsid env \
  MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-1}" \
  INFINI_ROOT="$HOST_PREFIX" \
  INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}" \
  INFINI_OPS_TRACE_CALLS=0 \
  INFINILM_SERVER_REQUEST_TIMEOUT="${INFINILM_SERVER_REQUEST_TIMEOUT:-600}" \
  PYTHONPATH="$HOST_W/python" \
  LD_LIBRARY_PATH="$HOST_W/python/infinilm/_lib:$HOST_PREFIX/lib${TL:+:$TL}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$PY" -c "import runpy, sys
if '${DEVICE}' != 'cpu':
    try:
        import torch
    except ImportError:
        pass
sys.argv = ['infinilm.server.inference_server'] + sys.argv[1:]
runpy.run_module('infinilm.server.inference_server', run_name='__main__', alter_sys=True)" \
    --model "$MODEL_PATH" --device "$DEVICE" --dtype "$DTYPE" \
    --host 127.0.0.1 --port "$PORT" --tp "${HOST_TP:-1}" \
    --attn "$ATTN" --max-cache-len "$CTX_LEN" \
    --max-new-tokens "$MAX_NEW_TOKENS" --max-batch-size 1 \
    --temperature 0 --top-k 1 --top-p 1 \
    --tool-call-parser "$PARSER" \
    "${EXTRA_ARGS[@]}" \
  > "$LOG_DIR/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
echo "$SERVER_PID" > "$LOG_DIR/server.pid"

if ! "$PY" "$SMOKE_HELPER" --url "http://127.0.0.1:${PORT}" \
     --pid "$SERVER_PID" --timeout "${STARTUP_TIMEOUT:-360}" --out-probe "$LOG_DIR/startup_probe.json"; then
  echo "start_model.sh: server failed health/smoke; see $LOG_DIR/server.log" >&2
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
  exit 1
fi
echo "start_model.sh: ready pid=$SERVER_PID port=$PORT ctx=$CTX_LEN model=$MODEL_PATH device=$DEVICE" >&2
